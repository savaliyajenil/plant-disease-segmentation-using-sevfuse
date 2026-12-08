"""Train and evaluate the SevFuse segmentation system.

This snapshot corresponds to the December 2026 system-level run. It records
validation metrics each epoch, selects the best validation-mIoU checkpoint,
and evaluates the test split after training. See README.md for data layout and
reproduction details.
"""

import argparse
import csv
import json
import math
import os
import sys
import warnings
import time
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

# Suppress known, non-actionable environment/version notices; keep runtime errors visible.
warnings.filterwarnings('ignore', message=r'On January 1, 2023, MMCV will release v2\.0\.0.*', category=UserWarning)
warnings.filterwarnings('ignore', message=r'Error fetching version info.*', category=UserWarning)
warnings.filterwarnings('ignore', message=r'Default ``avg_non_ignore`` is False.*', category=UserWarning)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Paths - all auto-detected, no hardcoding
# ---------------------------------------------------------------------------
_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = Path(os.environ.get('SEVFUSE_PROJECT_ROOT', _THIS_FILE.parent.parent)).resolve()
_DATA_ROOT = Path(os.environ.get(
    'SEVFUSE_DATA_ROOT', _PROJECT_ROOT / 'SegNeXt' / 'data' / 'Dataset_final')).resolve()
_RESULTS_ROOT = Path(os.environ.get(
    'SEVFUSE_RESULTS_ROOT', _PROJECT_ROOT / 'results')).resolve()

# Make sure project root is on sys.path so src.* imports work
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Also add SegNeXt repo root so mmseg.* imports work (needed by sevfuse_model)
_SEGNEXT_ROOT = Path(os.environ.get('SEGNEXT_ROOT', _PROJECT_ROOT / 'SegNeXt')).resolve()
if _SEGNEXT_ROOT.is_dir() and str(_SEGNEXT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SEGNEXT_ROOT))

# ---------------------------------------------------------------------------
# Albumentations - required for augmentation
# ---------------------------------------------------------------------------
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except ImportError:
    print('[ERROR] albumentations not installed. Run: pip install albumentations')
    sys.exit(1)

# ---------------------------------------------------------------------------
# Local model imports
# ---------------------------------------------------------------------------
from src.models.sevfuse_model import get_sevfuse_model
from src.models.lovasz_loss import LovaszSoftmaxLoss
from shared_final_augmentation import SegNeXtStyleTrainTransform

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLASSES = [
    'background',
    'potato_early_blight',
    'potato_late_blight',
    'tomato_bacterial_leaf_spot',
    'tomato_early_blight',
    'tomato_late_blight',
    'tomato_leaf_mold',
    'tomato_mosaic_virus',
    'tomato_septoria_leaf_spot',
    'tomato_yellow_leaf_curl_virus',
]
NUM_CLASSES   = len(CLASSES)
IGNORE_INDEX  = 255
DISEASE_IDX   = list(range(1, NUM_CLASSES))   # all except background

# CE stays unweighted because the disease-heavy sampler already balances image exposure.
# Extreme class weights combined with sampling caused unstable class swings.
CLASS_WEIGHT = torch.ones(NUM_CLASSES, dtype=torch.float32)


# Severity thresholds: disease-pixel ratio -> ordinal grade 0-4
SEV_THRESHOLDS = [0.02, 0.10, 0.25, 0.50]   # 5 levels: none/mild/mod/severe/critical

# Colour palette for plots (potato=orange, tomato=red family, bg=grey)
PALETTE = {
    'background':                    '#9E9E9E',
    'potato_early_blight':           '#FF8C00',
    'potato_late_blight':            '#E65100',
    'tomato_bacterial_leaf_spot':    '#C0392B',
    'tomato_early_blight':           '#E74C3C',
    'tomato_late_blight':            '#EC407A',
    'tomato_leaf_mold':              '#AB47BC',
    'tomato_mosaic_virus':           '#7E57C2',
    'tomato_septoria_leaf_spot':     '#5C6BC0',
    'tomato_yellow_leaf_curl_virus': '#29B6F6',
}
COLORS = [PALETTE[c] for c in CLASSES]


# ===========================================================================
# Dataset
# ===========================================================================
class PotatoTomatoSegDataset(Dataset):
    """
    Reads SegNeXt-format data: img_dir/{split}/ + ann_dir/{split}/
    Masks are PNG with class indices 0-9. Pixel value 255 = ignore.

    For each image the __getitem__ also computes:
    - severity_grade  (int 0-4): ordinal bin from disease-pixel ratio
    - boundary        (float HxW): 1 at class-transition pixels, 0 elsewhere
    """

    def __init__(self, data_root: Path, split: str, transform=None):
        self.img_dir  = data_root / 'img_dir'  / split
        self.ann_dir  = data_root / 'ann_dir'  / split
        self.transform = transform

        # Match image files to mask files by stem.
        # Mask filenames follow the convention:  {image_stem}_labelTrainIds.png
        img_exts = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
        img_files = sorted([f for f in self.img_dir.iterdir()
                            if f.suffix in img_exts])
        self.records = []
        for img_path in img_files:
            # Primary convention: stem + _labelTrainIds.png (SegNeXt dataset)
            mask_path = self.ann_dir / (img_path.stem + '_labelTrainIds.png')
            if not mask_path.exists():
                # Fallback: exact same stem + .png
                mask_path = self.ann_dir / (img_path.stem + '.png')
            if not mask_path.exists():
                # Fallback: exact same filename (image is also a .png)
                mask_path = self.ann_dir / img_path.name
            if mask_path.exists():
                self.records.append((img_path, mask_path))
        print(f'[Dataset] {split}: {len(self.records)} image-mask pairs from {self.img_dir}')

    def __len__(self):
        return len(self.records)

    @staticmethod
    def _severity_grade(mask_np: np.ndarray) -> int:
        """Compute ordinal severity grade (0-4) from mask."""
        valid  = mask_np != IGNORE_INDEX
        if valid.sum() == 0:
            return 0
        disease = ((mask_np > 0) & valid).sum()
        ratio   = float(disease) / float(valid.sum())
        grade   = sum(ratio > t for t in SEV_THRESHOLDS)   # 0-4
        return grade

    @staticmethod
    def _boundary(mask_np: np.ndarray) -> np.ndarray:
        """
        1 at class-transition pixels, 0 elsewhere.
        Uses 33x3 max/min pooling - class boundaries appear where max != min.
        ignore pixels (255) are excluded.
        """
        m = torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        # Treat ignore pixels as a neutral distinct value for pool ops
        m_safe = m.clone()
        m_safe[m == 255] = -1.0
        mx = F.max_pool2d(m_safe, kernel_size=3, stride=1, padding=1)
        mn = -F.max_pool2d(-m_safe, kernel_size=3, stride=1, padding=1)
        bnd = ((mx - mn) > 0.5).float().squeeze(0).squeeze(0).numpy()
        bnd[mask_np == IGNORE_INDEX] = 0.0   # don't supervise on ignore pixels
        return bnd

    def __getitem__(self, idx):
        img_path, mask_path = self.records[idx]

        image = np.array(Image.open(img_path).convert('RGB'), dtype=np.uint8)
        mask  = np.array(Image.open(mask_path),               dtype=np.uint8)

        # Ensure image and mask have the same spatial dimensions.
        # Some pairs may have minor size differences due to dataset preprocessing.
        # Use nearest-neighbour for mask to preserve exact class indices.
        if image.shape[:2] != mask.shape[:2]:
            h, w = image.shape[:2]
            mask_pil = Image.fromarray(mask)
            mask_pil = mask_pil.resize((w, h), Image.NEAREST)
            mask = np.array(mask_pil, dtype=np.uint8)

        # Severity target is computed from the augmented crop.

        if self.transform:
            aug = self.transform(image=image, mask=mask)
            image = aug['image']          # Tensor CxHxW  float32  normalised
            mask  = aug['mask'].long()    # Tensor HxW    int64
        mask_np = mask.cpu().numpy() if isinstance(mask, torch.Tensor) else mask
        severity = self._severity_grade(mask_np)

        boundary = self._boundary(
            mask.numpy() if isinstance(mask, torch.Tensor) else mask)
        boundary = torch.from_numpy(boundary).float().unsqueeze(0)  # 1xHxW

        return {
            'image':    image,
            'mask':     mask,
            'boundary': boundary,
            'severity': torch.tensor(severity, dtype=torch.long),
            'image_path': str(img_path),
            'mask_path': str(mask_path),
        }


# ===========================================================================
# Augmentation  -  IDENTICAL to SegNeXt training config
# ===========================================================================
def _pad_kwargs():
    """Return fill kwargs compatible with albumentations 1.x and 2.x."""
    import albumentations as _A
    major = int(_A.__version__.split('.')[0])
    if major >= 2:
        return dict(fill=0, fill_mask=IGNORE_INDEX)
    else:
        return dict(border_mode=0, value=0, mask_value=IGNORE_INDEX)


def _rotate_kwargs():
    """Return fill kwargs for Rotate compatible with albumentations 1.x and 2.x."""
    import albumentations as _A
    major = int(_A.__version__.split('.')[0])
    if major >= 2:
        return dict(fill=0, fill_mask=IGNORE_INDEX)
    else:
        return dict(border_mode=0, value=0, mask_value=IGNORE_INDEX)


class CategoryAwareTrainTransform:
    """SegNeXt-style random scale and crop with cat_max_ratio rejection."""
    def __init__(self, crop_size=512, cat_max_ratio=0.75):
        pad_kw = _pad_kwargs()
        rot_kw = _rotate_kwargs()
        self.crop_size = crop_size
        self.cat_max_ratio = cat_max_ratio
        self.pre = A.Compose([
            A.RandomScale(scale_limit=(-0.5, 1.0), p=1.0),
            A.PadIfNeeded(min_height=crop_size, min_width=crop_size, p=1.0, **pad_kw),
        ], is_check_shapes=False)
        self.post = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.126, contrast=0.5, saturation=0.5, hue=0.05, p=1.0),
            A.Rotate(limit=30, p=0.3, **rot_kw),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0),
            ToTensorV2(),
        ], is_check_shapes=False)

    def __call__(self, image, mask):
        out = self.pre(image=image, mask=mask)
        image, mask = out["image"], out["mask"]
        h, w = mask.shape[:2]
        ch = cw = self.crop_size
        best = None
        for _ in range(10):
            y = int(np.random.randint(0, h - ch + 1))
            x = int(np.random.randint(0, w - cw + 1))
            mi, mm = image[y:y+ch, x:x+cw], mask[y:y+ch, x:x+cw]
            valid = mm[mm != IGNORE_INDEX]
            if valid.size == 0:
                best = (mi, mm)
                continue
            _, counts = np.unique(valid, return_counts=True)
            best = (mi, mm)
            if float(counts.max()) / float(valid.size) <= self.cat_max_ratio:
                break
        return self.post(image=best[0], mask=best[1])


def get_train_transform(crop_size=512):
    # Shared SegNeXt-style augmentation for the controlled final comparison.
    return SegNeXtStyleTrainTransform(crop=crop_size, cat_max_ratio=0.75)


def get_val_transform(crop_size=512):
    # Shared deterministic evaluation: preserve aspect ratio, then pad to 512.
    pad_kw = _pad_kwargs()
    return A.Compose([
        A.LongestMaxSize(max_size=crop_size, p=1.0),
        A.PadIfNeeded(min_height=crop_size, min_width=crop_size, p=1.0, **pad_kw),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            max_pixel_value=255.0),
        ToTensorV2(),
    ], is_check_shapes=False)



# ===========================================================================
# Loss Functions
# ===========================================================================
def dice_loss(logits, targets, ignore_index=IGNORE_INDEX, smooth=1.0):
    """Multi-class Dice loss, properly handles ignore_index."""
    B, C, H, W = logits.shape
    probs  = F.softmax(logits, dim=1)
    valid  = (targets != ignore_index)
    t_safe = targets.clone()
    t_safe[~valid] = 0

    t_oh   = F.one_hot(t_safe, num_classes=C).permute(0, 3, 1, 2).float()
    vmask  = valid.unsqueeze(1).float()
    t_oh   = t_oh  * vmask
    probs  = probs  * vmask

    inter  = (probs * t_oh).sum(dim=(0, 2, 3))
    union  = probs.sum(dim=(0, 2, 3)) + t_oh.sum(dim=(0, 2, 3))
    dice   = (2.0 * inter + smooth) / (union + smooth)

    present = t_oh.sum(dim=(0, 2, 3)) > 0
    if present.any():
        return 1.0 - dice[present].mean()
    return 1.0 - dice.mean()


def ordinal_loss(logits, grades):
    """
    CORAL-style ordinal loss.
    logits : (B, num_thresholds=5)
    grades : (B,)  int 0-4
    """
    B, K = logits.shape
    targets = torch.zeros(B, K, device=logits.device, dtype=torch.float32)
    for b in range(B):
        g = grades[b].item()
        if g > 0:
            targets[b, :g] = 1.0
    return F.binary_cross_entropy_with_logits(logits, targets)


def boundary_loss(bnd_logits, bnd_targets):
    """
    BCE loss for boundary prediction.
    bnd_logits  : (B, 1, H, W)
    bnd_targets : (B, 1, H, W)  float, 0/1
    """
    pos_weight = torch.tensor([3.0], device=bnd_logits.device)
    return F.binary_cross_entropy_with_logits(
        bnd_logits, bnd_targets, pos_weight=pos_weight)


def compute_all_losses(outputs, batch, device, cw_ce, lovasz_fn,
                       lam_lovasz, lam_dice, lam_sev,
                       lam_aux, lam_bdry, use_boundary):
    """
    Compute full SevFuse loss.
    Returns (total_loss, dict_of_component_losses).
    """
    seg_logits, sev_logits, aux_list, bnd_logits = outputs

    # AMP safety: autocast produces float16 logits, but CrossEntropyLoss
    # with a float32 class-weight tensor requires float32 inputs.
    # Casting here is a no-op when already float32 (CPU / no-AMP).
    seg_logits = seg_logits.float()
    sev_logits = sev_logits.float()
    if aux_list:
        aux_list = [a.float() for a in aux_list]
    if bnd_logits is not None:
        bnd_logits = bnd_logits.float()

    masks    = batch['mask'].to(device)
    sevs     = batch['severity'].to(device)
    bnd_tgt  = batch['boundary'].to(device)

    # -- Main segmentation --------------------------------------------------
    l_ce     = cw_ce(seg_logits, masks)
    l_lovasz = lovasz_fn(seg_logits, masks)
    l_dice   = dice_loss(seg_logits, masks)
    l_seg    = l_ce + lam_lovasz * l_lovasz + lam_dice * l_dice

    # -- Ordinal severity ---------------------------------------------------
    l_sev = ordinal_loss(sev_logits, sevs)

    # -- Deep supervision (4 aux heads averaged) ----------------------------
    l_aux = torch.tensor(0.0, device=device)
    if aux_list:
        for aux in aux_list:
            l_aux = l_aux + cw_ce(aux, masks)
        l_aux = l_aux / len(aux_list)

    # -- Boundary (mild lambda) ---------------------------------------------
    l_bnd = torch.tensor(0.0, device=device)
    if use_boundary and bnd_logits is not None:
        l_bnd = boundary_loss(bnd_logits, bnd_tgt)

    total = (l_seg
             + lam_sev  * l_sev
             + lam_aux  * l_aux
             + lam_bdry * l_bnd)

    return total, {
        'total':   total.item(),
        'ce':      l_ce.item(),
        'lovasz':  l_lovasz.item(),
        'dice':    l_dice.item(),
        'seg':     l_seg.item(),
        'sev':     l_sev.item(),
        'aux':     l_aux.item(),
        'bnd':     l_bnd.item(),
    }


# ===========================================================================
# Metrics
# ===========================================================================
class SegMetrics:
    """Confusion-matrix based segmentation metrics."""

    def __init__(self, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX):
        self.C = num_classes
        self.ignore = ignore_index
        self.reset()

    def reset(self):
        self.cm = torch.zeros(self.C, self.C, dtype=torch.long)

    @torch.no_grad()
    def update(self, logits, targets):
        preds   = logits.argmax(dim=1).cpu().view(-1)
        targets = targets.cpu().view(-1)
        valid   = targets != self.ignore
        preds   = preds[valid]
        targets = targets[valid]
        # Fast scatter-add into confusion matrix
        idx = targets * self.C + preds
        cnt = torch.bincount(idx, minlength=self.C * self.C)
        self.cm += cnt.view(self.C, self.C)

    def compute(self):
        cm      = self.cm.float()
        tp      = cm.diag()
        fp      = cm.sum(0) - tp
        fn      = cm.sum(1) - tp
        present = cm.sum(1) > 0

        iou  = tp / (tp + fp + fn + 1e-10)
        dice = 2.0 * tp / (2.0 * tp + fp + fn + 1e-10)
        acc  = tp / (cm.sum(1) + 1e-10)
        f1   = 2.0 * iou / (1.0 + iou)      # exact F1 from IoU

        # Fixed ten-class averaging: absent classes count as zero, matching SegNeXt.
        miou        = iou.mean().item()
        mdice       = dice.mean().item()
        macc        = acc.mean().item()
        pixel_acc   = tp.sum().item() / (cm.sum().item() + 1e-10)
        disease_iou = iou[1:].mean().item()
        disease_f1  = f1[1:].mean().item()

        return {
            'mIoU':          miou,
            'mDice':         mdice,
            'mAcc':          macc,
            'pixel_acc':     pixel_acc,
            'disease_mIoU':  disease_iou,
            'disease_mF1':   disease_f1,
            'per_class_iou':  iou.tolist(),
            'per_class_dice': dice.tolist(),
            'per_class_acc':  acc.tolist(),
            'per_class_f1':   f1.tolist(),
        }


# ===========================================================================
# Display Helpers
# ===========================================================================
def _fmt(secs):
    secs = int(max(0, secs))
    h, r = divmod(secs, 3600)
    m, s = divmod(r, 60)
    return f'{h}h {m:02d}m {s:02d}s' if h else f'{m}m {s:02d}s'


def print_eta(epoch, total_epochs, it, total_iters, elapsed, speed, lr, loss):
    eta = speed * (total_iters - it)
    pct = 100.0 * it / max(total_iters, 1)
    filled = int(40 * it / max(total_iters, 1))
    bar = '#' * filled + '-' * (40 - filled)
    print(f'\n+' + '-' * 68 + '+')
    print(f'|  {"TRAINING PROGRESS":^66}  |')
    print(f'|  [{bar}] {pct:5.1f}%{" " * 11}|')
    print(f'|  Epoch {epoch:>3}/{total_epochs}  |  Iter {it:>7,}/{total_iters:,}  |  LR={lr:.3e}{" " * 5}|')
    print(f'|  Elapsed: {_fmt(elapsed):<12}  ETA: {_fmt(eta):<14}  loss={loss:.4f}  |')
    print(f'+' + '-' * 68 + '+\n')


def print_eval_table(epoch, metrics):
    pc_iou  = metrics['per_class_iou']
    pc_dice = metrics['per_class_dice']
    pc_f1   = metrics['per_class_f1']
    pc_acc  = metrics['per_class_acc']

    print('\n' + '=' * 76)
    print(f'  EVALUATION  @  Epoch {epoch}')
    print('-' * 76)
    print(f'  mIoU={metrics["mIoU"]*100:.2f}%  Disease-mIoU={metrics["disease_mIoU"]*100:.2f}%  '
          f'mDice={metrics["mDice"]*100:.2f}%  Acc={metrics["pixel_acc"]*100:.2f}%')
    print('-' * 76)
    print(f'  {"Class":<44}  {"IoU":>6}  {"Dice":>6}  {"F1":>6}  {"Acc":>6}')
    print(f'  {"-"*44}  {"---":>6}  {"----":>6}  {"--":>6}  {"---":>6}')
    for i, cls in enumerate(CLASSES):
        tag = '[bg]' if i == 0 else ('[P]' if 'potato' in cls else '[T]')
        print(f'  {cls+" "+tag:<48}'
              f'  {pc_iou[i]*100:>5.1f}%'
              f'  {pc_dice[i]*100:>5.1f}%'
              f'  {pc_f1[i]*100:>5.1f}%'
              f'  {pc_acc[i]*100:>5.1f}%')
    print('=' * 76 + '\n')


# ===========================================================================
# Weighted Sampler - disease-heavy images sampled more often
# ===========================================================================
def compute_sample_weights(dataset, power=1.0):
    """Image-level class-aware sampling; power < 1 softens reweighting."""
    print("[Sampler] Computing inverse-square-root disease-class image weights...")
    class_image_counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    image_classes = []
    for _, mask_path in dataset.records:
        mask = np.array(Image.open(mask_path), dtype=np.uint8)
        present = np.unique(mask)
        present = [int(c) for c in present if 0 < c < NUM_CLASSES]
        image_classes.append(present)
        for cls in present:
            class_image_counts[cls] += 1
    inv = np.zeros(NUM_CLASSES, dtype=np.float64)
    valid = class_image_counts[1:] > 0
    inv[1:][valid] = 1.0 / np.sqrt(class_image_counts[1:][valid])
    weights = []
    for present in image_classes:
        weights.append(0.05 + (float(np.mean(inv[present])) if present else 0.0))
    weights = np.asarray(weights, dtype=np.float32)
    weights /= max(float(weights.mean()), 1e-12)
    weights = np.power(np.maximum(weights, 1e-12), float(power))
    weights /= max(float(weights.mean()), 1e-12)
    print(f"[Sampler] tempered class-aware weights (power={power:.2f}): min={weights.min():.3f} max={weights.max():.3f} mean={weights.mean():.3f}")
    return torch.tensor(weights, dtype=torch.float32)


# ===========================================================================
def compute_class_weights(dataset):
    """Capped inverse-square-root pixel weights, computed from training masks."""
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    for _, path in dataset.records:
        mask = np.array(Image.open(path), dtype=np.uint8)
        valid = mask != IGNORE_INDEX
        if valid.any():
            ids, nums = np.unique(mask[valid], return_counts=True)
            for cls, n in zip(ids, nums):
                if 0 <= int(cls) < NUM_CLASSES: counts[int(cls)] += int(n)
    freq = counts / max(counts.sum(), 1.0)
    df = freq[1:][freq[1:] > 0]
    ref = float(np.median(df)) if df.size else 1.0
    w = np.ones(NUM_CLASSES, dtype=np.float32)
    w[0] = 0.5
    for cls in range(1, NUM_CLASSES):
        if freq[cls] > 0: w[cls] = float(np.clip(np.sqrt(ref / freq[cls]), 0.75, 3.0))
    w /= w.mean()
    strength = float(getattr(dataset, 'class_weight_strength', 1.0))
    w = 1.0 + strength * (w - 1.0)
    return torch.tensor(w, dtype=torch.float32)

# LR Scheduler (iteration-based PolyLR with warmup)
# ===========================================================================
class PolyLRWarmup:
    def __init__(self, optimizer, total_iters, warmup_iters,
                 base_lr, power=1.0, min_lr=1e-7, decoder_mult=3.0):
        self.opt          = optimizer
        self.total        = total_iters
        self.warmup       = warmup_iters
        self.base_lr      = base_lr
        self.power        = power
        self.min_lr       = min_lr
        self.decoder_mult = decoder_mult
        self._iter        = 0
        # Start at the warmup floor; the first optimizer update must not use
        # the full base LR before the first scheduler.step().
        for pg in self.opt.param_groups:
            pg['lr'] = self.min_lr * pg.get('lr_scale', 1.0)

    def step(self):
        self._iter += 1
        i = self._iter
        if i <= self.warmup:
            factor = i / max(1, self.warmup)
        else:
            progress = (i - self.warmup) / max(1, self.total - self.warmup)
            factor   = (1.0 - progress) ** self.power
        lr = self.min_lr + (self.base_lr - self.min_lr) * factor
        for pg in self.opt.param_groups:
            # Each parameter group carries its own scale. This remains correct
            # when the encoder is added after decoder-only warmup.
            pg['lr'] = lr * pg.get('lr_scale', 1.0)
        return lr

    def state_dict(self):
        return {'_iter': self._iter, 'total': self.total, 'warmup': self.warmup,
                'base_lr': self.base_lr, 'power': self.power, 'min_lr': self.min_lr,
                'decoder_mult': self.decoder_mult}

    def load_state_dict(self, state):
        for key in ('total', 'warmup', 'base_lr', 'power', 'min_lr', 'decoder_mult'):
            if key in state:
                setattr(self, key, state[key])
        self._iter = int(state.get('_iter', 0))
        if self._iter > 0:
            i = self._iter
            factor = i / max(1, self.warmup) if i <= self.warmup else (
                1.0 - (i - self.warmup) / max(1, self.total - self.warmup)) ** self.power
            lr = self.min_lr + (self.base_lr - self.min_lr) * factor
            for pg in self.opt.param_groups:
                pg['lr'] = lr * pg.get('lr_scale', 1.0)

    @property
    def current_lr(self):
        return self.opt.param_groups[0]['lr']


# ===========================================================================
# Training & Evaluation
# ===========================================================================
@torch.no_grad()
@torch.no_grad()
def recalibrate_encoder_batchnorm(model, loader, device, max_batches=40):
    """Match SegNeXt's train-only BatchNorm recalibration before evaluation."""
    encoder=model.encoder
    layers=[m for m in encoder.modules()
            if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
    if not layers: return 0
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum=None
    model.train()
    seen=0
    for batch in loader:
        if seen>=max_batches: break
        images=batch['image'].to(device,non_blocking=True)
        features=encoder(images)
        if not all(torch.isfinite(f).all() for f in features):
            raise FloatingPointError(f'Non-finite encoder output during BatchNorm recalibration batch {seen+1}')
        seen+=1
    if seen==0: raise RuntimeError('BatchNorm recalibration loader is empty')
    model.eval()
    for layer in layers:
        if not torch.isfinite(layer.running_mean).all() or not torch.isfinite(layer.running_var).all():
            raise FloatingPointError('Non-finite BatchNorm statistics after recalibration')
    return seen

def evaluate(model, loader, device, metrics_obj, cw_ce, lovasz_fn,
             lam_lovasz, lam_dice, lam_sev, lam_aux, lam_bdry, use_boundary):
    model.eval()
    metrics_obj.reset()
    total_loss = 0.0
    n = 0

    for batch in loader:
        images = batch['image'].to(device, non_blocking=True)
        # Full float32 - no autocast. Consistent with training loop.
        outputs = model(images)
        if not torch.isfinite(outputs[0]).all():
            raise FloatingPointError('Non-finite validation segmentation logits; refusing to record misleading metrics.')
        loss, _ = compute_all_losses(
            outputs, batch, device, cw_ce, lovasz_fn,
            lam_lovasz, lam_dice, lam_sev, lam_aux, lam_bdry, use_boundary)
        metrics_obj.update(outputs[0].float(), batch['mask'])
        total_loss += loss.item()
        n += 1

    return metrics_obj.compute(), total_loss / max(n, 1)


def train(args):
    # -- Directories ---------------------------------------------------------
    run_dir = _RESULTS_ROOT / args.run_name
    ckpt_dir = run_dir / 'checkpoints'
    plot_dir = run_dir / 'plots'
    for d in (run_dir, ckpt_dir, plot_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Keep the exact system-comparison recipe alongside every run's results.
    run_config = {
        'protocol': 'system-level comparison on the fixed Dataset_final split',
        'dataset_root': str(_DATA_ROOT),
        'model': 'SevFuse with pretrained MSCAN-L and lightweight FiLM-FPN decoder',
        'epochs_max': args.epochs,
        'early_stopping_patience': args.patience,
        'seed': args.seed,
        'crop_size': args.crop_size,
        'batch_size': args.batch_size,
        'workers': args.workers,
        'input_normalization': 'RGB ImageNet mean/std',
        'training_augmentation': 'shared SegNeXtStyleTrainTransform',
        'validation_test_preprocessing': 'shared deterministic resize/pad and RGB ImageNet normalization',
        'sampler': 'WeightedRandomSampler' if not args.no_weighted_sampler else 'random shuffle',
        'sampler_power': args.sampler_power,
        'optimizer': 'AdamW (SevFuse system recipe)',
        'decoder_lr': args.lr,
        'encoder_lr': args.encoder_lr,
        'weight_decay': args.weight_decay,
        'warmup_iters': args.warmup_iters,
        'class_weight_strength': args.class_weight_strength,
        'loss_weights': {
            'lovasz': args.lambda_lovasz, 'dice': args.lambda_dice,
            'severity': args.lambda_sev, 'auxiliary': args.lambda_aux,
            'boundary': 0.0 if args.no_boundary else args.lambda_bdry,
        },
        'test_policy': 'select checkpoint on validation mIoU, then evaluate test once',
    }
    (run_dir / 'run_config.json').write_text(
        json.dumps(run_config, indent=2), encoding='utf-8')

    log_path = run_dir / 'train.log'
    csv_path = run_dir / 'training_metrics.csv'

    # Preserve the trajectory when resuming; a fresh run starts clean.
    if csv_path.exists() and not args.resume:
        csv_path.unlink()

    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(message)s',
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(log_path, mode='a' if args.resume else 'w')],
        force=True)
    log = logging.getLogger('sevfuse')

    # -- Device & GPU check --------------------------------------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info('Device: %s', device)
    if device.type == 'cuda':
        total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        log.info('GPU: %s  |  VRAM: %.1f GB', torch.cuda.get_device_name(0), total_vram)
        if total_vram < 10:
            log.warning('VRAM < 10 GB - consider --batch_size 1 if OOM occurs')
        else:
            log.info('VRAM looks sufficient for batch_size=%d', args.batch_size)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    # -- Datasets & loaders --------------------------------------------------
    crop = args.crop_size
    train_ds = PotatoTomatoSegDataset(_DATA_ROOT, 'train', get_train_transform(crop))
    val_ds   = PotatoTomatoSegDataset(_DATA_ROOT, 'val',   get_val_transform(crop))
    bn_cal_ds = PotatoTomatoSegDataset(_DATA_ROOT, 'train', get_val_transform(crop))
    test_ds  = PotatoTomatoSegDataset(_DATA_ROOT, 'test',  get_val_transform(crop))

    # -- WeightedRandomSampler: disease-heavy images drawn more often ---------
    if args.no_weighted_sampler:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                  shuffle=True, num_workers=args.workers,
                                  pin_memory=True, drop_last=True)
        log.info('Sampler: standard random shuffle (weighted sampler disabled)')
    else:
        from torch.utils.data import WeightedRandomSampler
        sw      = compute_sample_weights(train_ds, power=args.sampler_power)
        sampler = WeightedRandomSampler(sw, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                  sampler=sampler, num_workers=args.workers,
                                  pin_memory=True, drop_last=True)
        log.info('Sampler: WeightedRandomSampler active (disease images favoured; power=%.2f)', args.sampler_power)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size,
                              shuffle=False, num_workers=args.workers, pin_memory=True)
    bn_cal_loader = DataLoader(bn_cal_ds, batch_size=args.batch_size,
                               shuffle=False, num_workers=args.workers, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size,
                              shuffle=False, num_workers=args.workers, pin_memory=True)

    iters_per_epoch = len(train_loader)
    total_iters     = args.epochs * iters_per_epoch
    warmup_iters    = args.warmup_iters
    log.info('Train %d  |  Val %d  |  Test %d  |  Iters/epoch %d  |  Total iters %d',
             len(train_ds), len(val_ds), len(test_ds), iters_per_epoch, total_iters)

    # -- Model ---------------------------------------------------------------
    model = get_sevfuse_model(
        num_classes=NUM_CLASSES, pretrained=True,
        embed_dim=args.embed_dim, backbone=args.backbone,
        light=args.light
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    n_dec = sum(p.numel() for n, p in model.named_parameters() if 'encoder' not in n) / 1e6
    log.info('SevFuse params: %.2fM total  (decoder: %.2fM)  light=%s',
             n_params, n_dec, args.light)

    # Warm-start loads weights only; optimizer and LR schedule are deliberately fresh.
    init_ckpt = None
    init_epoch = 0
    if not 0.0 <= args.sampler_power <= 1.0:
        raise ValueError('--sampler_power must be between 0 and 1')
    if not 0.0 <= args.class_weight_strength <= 1.0:
        raise ValueError('--class_weight_strength must be between 0 and 1')
    if args.init_from:
        if args.resume:
            raise ValueError('--init_from and --resume cannot be used together.')
        if not args.unfreeze_encoder:
            raise ValueError('Warm-start requires --unfreeze_encoder so all model stages remain trainable.')
        init_path = Path(args.init_from).expanduser().resolve()
        if not init_path.is_file():
            raise FileNotFoundError(f'Warm-start checkpoint not found: {init_path}')
        init_ckpt = torch.load(init_path, map_location=device)
        if 'model_state_dict' not in init_ckpt or 'metrics' not in init_ckpt:
            raise ValueError(f'Checkpoint lacks model weights or validation metrics: {init_path}')
        model.load_state_dict(init_ckpt['model_state_dict'], strict=True)
        init_epoch = int(init_ckpt.get('epoch', 0))
        log.info('Warm-started model weights from %s (source epoch %d; validation mIoU %.4f)',
                 init_path, init_epoch, init_ckpt['metrics']['mIoU'])

    # -- Encoder freezing (default ON) ----------------------------------------
    # The MSCAN-L encoder is pretrained and already produces good features
    # (same backbone that powered SegNeXt to 31.22% mIoU). The decoder has
    # ~40M params to learn from scratch - it needs ALL the gradient signal.
    # Freezing the encoder lets us use a higher decoder LR without risk.
    if not args.unfreeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
        n_frozen    = sum(p.numel() for p in model.encoder.parameters()) / 1e6
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        log.info('Encoder FROZEN: %.2fM frozen, %.2fM trainable (decoder only)',
                 n_frozen, n_trainable)

    # -- Optimizer -----------------------------------------------------------
    if not args.unfreeze_encoder:
        # Decoder-only training with single param group
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW([{
            'params': trainable_params,
            'lr': args.lr,
'lr_scale': 1.0, 'role': 'decoder',
        }], weight_decay=args.weight_decay)
        scheduler = PolyLRWarmup(optimizer, total_iters, warmup_iters,
                                  base_lr=args.lr, power=1.0, min_lr=1e-7,
                                  decoder_mult=1.0)
    else:
        # Joint encoder+decoder training (two param groups)
        encoder_params = list(model.encoder.parameters())
        encoder_ids    = set(id(p) for p in encoder_params)
        decoder_params = [p for p in model.parameters() if id(p) not in encoder_ids]
        optimizer = torch.optim.AdamW([
{'params': encoder_params, 'lr': args.encoder_lr, 'lr_scale': args.encoder_lr / args.lr, 'role': 'encoder'},
{'params': decoder_params, 'lr': args.lr, 'lr_scale': args.lr_decoder_mult, 'role': 'decoder'},
        ], weight_decay=args.weight_decay)
        scheduler = PolyLRWarmup(optimizer, total_iters, warmup_iters,
                                  base_lr=args.lr, power=1.0, min_lr=1e-7,
                                  decoder_mult=args.lr_decoder_mult)

    # AMP is intentionally DISABLED (full float32).
    log.info('AMP: DISABLED (full float32 training)')

    # -- Loss functions -------------------------------------------------------
    train_ds.class_weight_strength = args.class_weight_strength
    cw = compute_class_weights(train_ds).to(device)
    cw_ce     = nn.CrossEntropyLoss(weight=cw, ignore_index=IGNORE_INDEX,
                                     label_smoothing=args.label_smoothing)
    lovasz_fn = LovaszSoftmaxLoss(classes='present', per_image=False, ignore=IGNORE_INDEX)

    # -- Metrics objects -----------------------------------------------------
    train_metrics = SegMetrics()
    val_metrics   = SegMetrics()

    # -- CSV header ----------------------------------------------------------
    csv_fields = ['epoch', 'train_loss', 'ce_loss', 'lovasz_loss', 'dice_loss',
                  'sev_loss', 'aux_loss', 'bnd_loss',
                  'val_mIoU', 'val_disease_mIoU', 'val_mDice', 'val_mAcc',
                  'val_pixel_acc', 'val_disease_mF1', 'lr'] + \
                 [f'val_IoU_{c}' for c in CLASSES]
    if args.init_from:
        # Carry forward only the source trajectory up to the checkpoint epoch.
        # The source run's later epochs came from a different checkpoint branch.
        source_csv = Path(args.init_from).expanduser().resolve().parent.parent / 'training_metrics.csv'
        prior_rows = []
        if source_csv.is_file():
            with open(source_csv, newline='', encoding='utf-8-sig') as src:
                for row in csv.DictReader(src):
                    try:
                        if int(float(row.get('epoch', -1))) <= init_epoch:
                            prior_rows.append(row)
                    except (TypeError, ValueError):
                        continue
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            for row in prior_rows:
                writer.writerow({key: row.get(key, '') for key in csv_fields})
        log.info('Seeded validation/loss history with %d source epochs through epoch %d',
                 len(prior_rows), init_epoch)
    elif not args.resume or not csv_path.exists():
        with open(csv_path, 'w', newline='') as f:
            csv.DictWriter(f, fieldnames=csv_fields).writeheader()

    # -- Initialize checkpoint selection for fresh or warm-start runs ----------
    start_epoch = 1
    epoch_offset = 0
    best_miou   = 0.0
    best_epoch  = 0
    if init_ckpt is not None:
        epoch_offset = init_epoch
        best_miou = float(init_ckpt['metrics']['mIoU'])
        best_epoch = init_epoch
        seed_ckpt = {'epoch': best_epoch, 'phase_epoch': 0,
                     'model_state_dict': model.state_dict(),
                     'metrics': init_ckpt['metrics'],
                     'warm_start_source': str(Path(args.init_from).resolve())}
        torch.save(seed_ckpt, ckpt_dir / 'best.pth')
        torch.save(seed_ckpt, ckpt_dir / 'last.pth')
        log.info('Warm-start baseline retained as best checkpoint: %.4f at source epoch %d',
                 best_miou, best_epoch)
    elif args.resume:
        ckpt_path = ckpt_dir / 'last.pth'
        if not ckpt_path.exists():
            raise FileNotFoundError(f'--resume requested but checkpoint not found: {ckpt_path}')
        ckpt = torch.load(ckpt_path, map_location=device)
        required = ('optimizer_state_dict', 'scheduler_state_dict', 'phase_epoch')
        missing = [key for key in required if key not in ckpt]
        if missing:
            raise RuntimeError(f'Checkpoint is weights-only and cannot be exactly resumed (missing {missing}); use --init_from for a fresh-optimizer warm start.')
        resume_phase_epoch = int(ckpt['phase_epoch'])
        # Recreate staged-unfreeze parameter groups in their original order
        # before loading AdamW state. Otherwise the checkpoint's optimizer
        # (decoder + already-unfrozen MSCAN stages) cannot match the fresh
        # decoder-only optimizer created above.
        if not args.unfreeze_encoder and args.unfreeze_at > 0:
            for unfreeze_epoch in range(args.unfreeze_at,
                                        resume_phase_epoch + 1,
                                        args.unfreeze_interval):
                stage = 4 - ((unfreeze_epoch - args.unfreeze_at) // args.unfreeze_interval)
                if not 1 <= stage <= 4:
                    continue
                backbone = model.encoder.backbone
                modules = [getattr(backbone, f'patch_embed{stage}'),
                           getattr(backbone, f'block{stage}'),
                           getattr(backbone, f'norm{stage}')]
                stage_params = []
                for module in modules:
                    for parameter in module.parameters():
                        parameter.requires_grad = True
                        stage_params.append(parameter)
                optimizer.add_param_group({
                    'params': stage_params,
                    'lr': args.encoder_lr,
                    'lr_scale': args.encoder_lr / args.lr,
                    'role': 'encoder',
                    'weight_decay': args.weight_decay,
                })
        saved_groups = ckpt['optimizer_state_dict'].get('param_groups', [])
        current_groups = optimizer.param_groups
        if len(saved_groups) != len(current_groups):
            raise RuntimeError(
                f'Resume optimizer group mismatch: checkpoint has {len(saved_groups)} '
                f'groups, reconstructed {len(current_groups)}. Check unfreeze settings.')
        for group_index, (saved_group, current_group) in enumerate(zip(saved_groups, current_groups)):
            if len(saved_group.get('params', [])) != len(current_group['params']):
                raise RuntimeError(
                    f'Resume optimizer parameter mismatch in group {group_index}: '
                    f'checkpoint has {len(saved_group.get("params", []))}, '
                    f'reconstructed {len(current_group["params"])}. Check model/config.')
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = int(ckpt['phase_epoch']) + 1
        epoch_offset = int(ckpt['epoch']) - int(ckpt['phase_epoch'])
        best_miou = float(ckpt['best_miou'])
        best_epoch = int(ckpt['best_epoch'])
        no_improve_start = int(ckpt.get('no_improve', 0))
        log.info('Exact resume from phase epoch %d (global epoch %d); best mIoU %.4f',
                 start_epoch - 1, int(ckpt['epoch']), best_miou)
        if 'rng_state' in ckpt:
            torch.set_rng_state(ckpt['rng_state']['torch_cpu'])
            if torch.cuda.is_available() and ckpt['rng_state'].get('torch_cuda'):
                torch.cuda.set_rng_state_all(ckpt['rng_state']['torch_cuda'])
            np.random.set_state(ckpt['rng_state']['numpy'])

    # -- Training loop -------------------------------------------------------
    no_improve  = locals().get('no_improve_start', 0)
    history     = []
    t0          = time.time()
    global_iter = (start_epoch - 1) * iters_per_epoch

    if not args.unfreeze_encoder:
        log.info('Optimizer: decoder_lr=%.2e  encoder=FROZEN  warmup=%d iters',
                 args.lr, warmup_iters)
    else:
        log.info('Optimizer: encoder_lr=%.2e  decoder_lr=%.2e  warmup=%d iters',
                 args.encoder_lr, args.lr, warmup_iters)
    log.info('Class weights (strength %.2f): %s', args.class_weight_strength,
             ', '.join(f'{v:.2f}' for v in cw.detach().cpu().tolist()))
    log.info('Loss weights: Lovasz=%.2f  Dice=%.2f  Sev=%.2f  Aux=%.2f  Bnd=%.2f  Boundary=%s',
             args.lambda_lovasz, args.lambda_dice, args.lambda_sev,
             args.lambda_aux, args.lambda_bdry,
             'OFF' if args.no_boundary else 'ON')
    log.info('Training phase epochs %d to %d  |  global epochs %d to %d  |  Stage 1 ends at local epoch %d',
             start_epoch, args.epochs, start_epoch + epoch_offset,
             args.epochs + epoch_offset, args.stage1_epochs)
    if init_ckpt is not None:
        log.info('Warm-start schedule: fresh AdamW; decoder LR %.2e, encoder LR %.2e; %d updates, warmup %d',
                 args.lr, args.encoder_lr, total_iters, warmup_iters)
    if not args.unfreeze_encoder and args.unfreeze_at > 0:
        log.info('Encoder stages start unfreezing at epoch %d, every %d epochs, lr=%.2e',
                 args.unfreeze_at, args.unfreeze_interval, args.encoder_lr)

    for epoch in range(start_epoch, args.epochs + 1):
        # -- Encoder unfreeze (if scheduled) ---------------------------------
        # Gradually unfreeze MSCAN stages from deepest to shallowest.
        if (not args.unfreeze_encoder and args.unfreeze_at > 0
                and epoch >= args.unfreeze_at
                and (epoch - args.unfreeze_at) % args.unfreeze_interval == 0):
            stage = 4 - ((epoch - args.unfreeze_at) // args.unfreeze_interval)
            if 1 <= stage <= 4:
                backbone = model.encoder.backbone
                modules = [getattr(backbone, f"patch_embed{stage}"),
                           getattr(backbone, f"block{stage}"),
                           getattr(backbone, f"norm{stage}")]
                params = []
                for module in modules:
                    for p in module.parameters():
                        p.requires_grad = True
                        params.append(p)
                optimizer.add_param_group({
                    "params": params, "lr": args.encoder_lr,
                    "lr_scale": args.encoder_lr / args.lr, "role": "encoder",
                    "weight_decay": args.weight_decay,
                })
                log.info(">>> UNFROZE MSCAN stage %d at lr=%.2e <<<", stage, args.encoder_lr)
        model.train()
        epoch_losses = defaultdict(float)
        n_batches    = 0
        last_loss    = 0.0

        for batch in train_loader:
            images = batch['image'].to(device, non_blocking=True)
            global_iter += 1

            # -- Staged training -----------------------------------------------
            # Stage 1: CE + Lovasz + Dice only. Forces learning disease features
            #          before the competing auxiliary/severity/boundary signals
            #          cause background collapse.
            # Stage 2: All losses enabled once disease features are established.
            # Ramp multi-task novelty in after a short segmentation warm-up.
            aux_scale = (1.0 if init_ckpt is not None else
                         max(0.0, min(1.0,
                             (epoch - args.stage1_epochs) / max(1, args.aux_ramp_epochs))))
            use_bnd = (aux_scale > 0.0) and (not args.no_boundary)
            lam_aux_ep = args.lambda_aux * aux_scale
            lam_sev_ep = args.lambda_sev * aux_scale
            lam_bdry_ep = args.lambda_bdry * aux_scale

            optimizer.zero_grad()

            # Full float32 - no AMP. AMP's GradScaler silently skips updates
            # on NaN gradients from deformable convolutions, locking the model
            # into predicting all-background. float32 is slower but guaranteed.
            outputs = model(images)
            loss, ld = compute_all_losses(
                outputs, batch, device, cw_ce, lovasz_fn,
                args.lambda_lovasz, args.lambda_dice, lam_sev_ep,
                lam_aux_ep, lam_bdry_ep,
                use_boundary=use_bnd)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, iter {global_iter}; stopping before corrupting weights.")
            loss.backward()
            if args.grad_clip > 0:
                for group in optimizer.param_groups:
                    params = [p for p in group["params"] if p.grad is not None]
                    limit = args.encoder_grad_clip if group.get("role") == "encoder" else args.grad_clip
                    if params:
                        torch.nn.utils.clip_grad_norm_(params, limit)

            optimizer.step()
            lr = scheduler.step()

            for k, v in ld.items():
                epoch_losses[k] += v
            n_batches += 1
            last_loss  = ld['total']
            train_metrics.update(outputs[0].float(), batch['mask'])

            # ETA progress every 50 iters
            if global_iter % 50 == 0:
                elapsed = time.time() - t0
                speed   = elapsed / global_iter
                print_eta(epoch, args.epochs, global_iter, total_iters,
                          elapsed, speed, lr, last_loss)

        for k in epoch_losses:
            epoch_losses[k] /= max(n_batches, 1)

        # -- Stage banner -------------------------------------------------------
        in_stage1 = (init_ckpt is None and epoch <= args.stage1_epochs)
        if in_stage1:
            print(f'\n  [STAGE 1 - epoch {epoch}/{args.stage1_epochs}]  '
                  f'CE + Lovasz + Dice only | Disease features loading...')
        elif init_ckpt is not None:
            print(f'\n  [WARM START - global epoch {epoch + epoch_offset}]  '
                  f'Full loss suite active | Aux + Severity + Boundary ON')
        else:
            stage2_ep = epoch - args.stage1_epochs
            print(f'\n  [STAGE 2 - epoch {stage2_ep}]  '
                  f'Full loss suite active | Aux + Severity + Boundary ON')

        # -- Validation ---------------------------------------------------------
        bn_batches = recalibrate_encoder_batchnorm(model, bn_cal_loader, device, max_batches=40)
        log.info('Recalibrated encoder BatchNorm statistics from %d unaugmented training batches', bn_batches)
        torch.save({'epoch': epoch + epoch_offset, 'phase_epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'status': 'pre_validation'}, ckpt_dir / 'pre_validation.pth')
        val_m, val_loss = evaluate(
            model, val_loader, device, val_metrics, cw_ce, lovasz_fn,
            args.lambda_lovasz, args.lambda_dice, args.lambda_sev,
            args.lambda_aux, args.lambda_bdry, not args.no_boundary)

        global_epoch = epoch + epoch_offset
        print_eval_table(global_epoch, val_m)

        improved = val_m['mIoU'] > best_miou + 0.001
        if improved:
            best_miou  = val_m['mIoU']
            best_epoch = global_epoch
            no_improve = 0
            torch.save({'epoch': global_epoch, 'phase_epoch': epoch,
                        'model_state_dict': model.state_dict(), 'metrics': val_m,
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'best_miou': best_miou, 'best_epoch': best_epoch,
                        'no_improve': no_improve, 'warm_start_source': args.init_from,
                        'rng_state': {'torch_cpu': torch.get_rng_state(),
                                      'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                                      'numpy': np.random.get_state()}}, ckpt_dir / 'best.pth')
            log.info('  [NEW BEST] epoch %d  mIoU=%.4f  Disease-mIoU=%.4f  saved best.pth',
                     global_epoch, val_m['mIoU'], val_m['disease_mIoU'])
        else:
            no_improve += 1
            log.info('  No improvement (%d/%d)  best mIoU=%.4f',
                     no_improve, args.patience, best_miou)

        # Keep the new run's model state and validation record at every epoch.
        torch.save({'epoch': global_epoch, 'phase_epoch': epoch,
                    'model_state_dict': model.state_dict(), 'metrics': val_m,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_miou': best_miou, 'best_epoch': best_epoch,
                    'no_improve': no_improve, 'warm_start_source': args.init_from,
                    'rng_state': {'torch_cpu': torch.get_rng_state(),
                                  'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                                  'numpy': np.random.get_state()}}, ckpt_dir / 'last.pth')

        # CSV row
        row = {
            'epoch':           global_epoch,
            'train_loss':      epoch_losses['total'],
            'ce_loss':         epoch_losses['ce'],
            'lovasz_loss':     epoch_losses['lovasz'],
            'dice_loss':       epoch_losses['dice'],
            'sev_loss':        epoch_losses['sev'],
            'aux_loss':        epoch_losses['aux'],
            'bnd_loss':        epoch_losses['bnd'],
            'val_mIoU':        val_m['mIoU'],
            'val_disease_mIoU':val_m['disease_mIoU'],
            'val_mDice':       val_m['mDice'],
            'val_mAcc':        val_m['mAcc'],
            'val_pixel_acc':   val_m['pixel_acc'],
            'val_disease_mF1': val_m['disease_mF1'],
            'lr':              lr,
        }
        for i, c in enumerate(CLASSES):
            row[f'val_IoU_{c}'] = val_m['per_class_iou'][i]
        with open(csv_path, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=csv_fields).writerow(
                {k: f'{v:.6f}' if isinstance(v, float) else v for k, v in row.items()})

        history.append({**row, **{k: val_m[k] for k in val_m}})

        # Early stopping
        if no_improve >= args.patience:
            log.info('Early stopping at epoch %d. Best mIoU=%.4f @ epoch %d',
                     global_epoch, best_miou, best_epoch)
            break

    log.info('Training finished. Best val mIoU=%.4f @ epoch %d', best_miou, best_epoch)

    # -- Test set evaluation -------------------------------------------------
    log.info('Loading best checkpoint for test evaluation...')
    ckpt = torch.load(ckpt_dir / 'best.pth', map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    test_m, _ = evaluate(model, test_loader, device, val_metrics, cw_ce, lovasz_fn,
                         args.lambda_lovasz, args.lambda_dice, args.lambda_sev,
                         args.lambda_aux, args.lambda_bdry, not args.no_boundary)

    log.info('=' * 60)
    log.info('TEST RESULTS (SevFuse)')
    log.info('=' * 60)
    log.info('mIoU          : %.4f', test_m['mIoU'])
    log.info('Disease mIoU  : %.4f', test_m['disease_mIoU'])
    log.info('mDice         : %.4f', test_m['mDice'])
    log.info('Pixel Acc     : %.4f', test_m['pixel_acc'])
    log.info('Disease F1    : %.4f', test_m['disease_mF1'])
    log.info('-' * 40)
    for i, cls in enumerate(CLASSES):
        log.info('  %-40s IoU=%.4f', cls, test_m['per_class_iou'][i])

    test_m['test_images'] = len(test_ds)
    test_m['test_classes_present'] = sorted({
        int(label) for _, mask_path in test_ds.records
        for label in np.unique(np.array(Image.open(mask_path), dtype=np.uint8))
        if 0 <= int(label) < NUM_CLASSES})
    test_payload = {'best_epoch': best_epoch, 'best_val_mIoU': best_miou,
                    'warm_start_source': args.init_from,
                    'additional_epochs': args.epochs if args.init_from else 0, 'test': test_m}
    (run_dir / 'test_results.json').write_text(json.dumps(test_payload, indent=2))
    report = ['# Final Test Report - SevFuse', '',
        f'- Selected checkpoint: epoch {best_epoch}, selected by validation mIoU.',
        (f'- Warm-start source: {args.init_from}; up to {args.epochs} additional epochs with a fresh AdamW optimizer.' if args.init_from else ''),
        f'- Best validation mIoU: {best_miou*100:.2f}%.',
        f'- Held-out test split: {len(test_ds)} image-mask pairs; {len(test_m["test_classes_present"])}/{NUM_CLASSES} classes represented.',
        '- Test set was evaluated after validation-based checkpoint selection. The fixed test split was inspected in earlier experiments, so this comparison is exploratory.', '',
        '## Test metrics', '', '| Metric | Score |', '|---|---:|',
        f'| 10-class mIoU | {test_m["mIoU"]*100:.2f}% |',
        f'| Disease mIoU | {test_m["disease_mIoU"]*100:.2f}% |',
        f'| mDice | {test_m["mDice"]*100:.2f}% |',
        f'| mAcc | {test_m["mAcc"]*100:.2f}% |',
        f'| Pixel accuracy | {test_m["pixel_acc"]*100:.2f}% |',
        f'| Disease mF1 | {test_m["disease_mF1"]*100:.2f}% |', '',
        '## Per-class test metrics', '', '| Class | IoU | Dice | F1 | Class accuracy |', '|---|---:|---:|---:|---:|']
    for i, cls in enumerate(CLASSES):
        report.append(f'| {cls} | {test_m["per_class_iou"][i]*100:.2f}% | {test_m["per_class_dice"][i]*100:.2f}% | {test_m["per_class_f1"][i]*100:.2f}% | {test_m["per_class_acc"][i]*100:.2f}% |')
    report += ['', '## Plots', '', '![Validation metrics](plots/01_miou_progression.png)', '', '![Aggregate test metrics](plots/07_test_aggregate_metrics.png)', '', '![Per-class test metrics](plots/03_best_checkpoint_per_class.png)', '']
    (run_dir / 'Final_test_report_Sevfuse.md').write_text('\n'.join(report), encoding='utf-8')

    # -- Post-training plots -------------------------------------------------
    _generate_plots(csv_path, test_m, best_epoch, plot_dir, run_dir, args)
    log.info('All plots saved to %s', plot_dir)
    log.info('Run complete.')


# ===========================================================================
# Post-Training Plots  (same style as SegNeXt run)
# ===========================================================================
def _generate_plots(csv_path, test_m, best_epoch, plot_dir, run_dir, args):
    import csv as _csv

    rows = []
    with open(csv_path, newline='') as f:
        for r in _csv.DictReader(f):
            rows.append({k: float(v) if k != 'epoch' else int(v) for k, v in r.items()})

    if not rows:
        return

    epochs    = [r['epoch'] for r in rows]
    miou_v    = [r['val_mIoU'] * 100       for r in rows]
    dis_miou  = [r['val_disease_mIoU'] * 100 for r in rows]
    mdice_v   = [r['val_mDice'] * 100      for r in rows]
    macc_v    = [r['val_mAcc'] * 100       for r in rows]
    tloss     = [r['train_loss']            for r in rows]
    ce_loss   = [r['ce_loss']               for r in rows]
    lov_loss  = [r['lovasz_loss']           for r in rows]
    dic_loss  = [r['dice_loss']             for r in rows]
    lrs       = [r['lr']                    for r in rows]

    def save(fig, name):
        p = plot_dir / name
        fig.savefig(p, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'  Saved: {name}')

    # Aggregate metrics on the held-out test set, evaluated once at best checkpoint.
    aggregate = [('mIoU','mIoU'),('Disease mIoU','disease_mIoU'),('mDice','mDice'),('mAcc','mAcc'),('Pixel accuracy','pixel_acc'),('Disease mF1','disease_mF1')]
    fig, ax = plt.subplots(figsize=(10,5))
    agg_values=[test_m[k]*100 for _,k in aggregate]
    bars=ax.bar([name for name,_ in aggregate],agg_values,color=['#1565C0','#F44336','#4CAF50','#FF9800','#888888','#8758A5'])
    ax.set_ylim(0,100); ax.set_ylabel('Test score (%)'); ax.set_title('SevFuse held-out test metrics'); ax.grid(axis='y',alpha=.3)
    for bar,value in zip(bars,agg_values): ax.text(bar.get_x()+bar.get_width()/2,value+1,f'{value:.2f}%',ha='center',fontsize=9)
    fig.tight_layout(); save(fig,'07_test_aggregate_metrics.png')

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(epochs, miou_v,   color='#2196F3', lw=2.5, marker='o', ms=5,
            label='mIoU (all classes)')
    ax.plot(epochs, dis_miou, color='#F44336', lw=2,   marker='s', ms=4,
            ls='--', label='Disease mIoU')
    ax.plot(epochs, mdice_v,  color='#4CAF50', lw=1.5, marker='^', ms=4,
            ls=':', label='mDice')
    ax.plot(epochs, macc_v,   color='#FF9800', lw=1.5, marker='v', ms=4,
            ls='-.', label='mAcc')
    ax.axvline(best_epoch, color='gold', lw=2, ls='--',
               label=f'Best @ epoch {best_epoch}')
    ax.scatter([best_epoch], [max(miou_v)], s=120, color='gold', zorder=5)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('SevFuse training progression\n'
                 '10-Class Plant Disease Segmentation  |  Potato & Tomato',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    ax.set_ylim(0, max(miou_v) * 1.3)
    fig.tight_layout(); save(fig, '01_miou_progression.png')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(epochs, tloss,    color='#1565C0', lw=2, label='Total loss')
    axes[0].plot(epochs, ce_loss,  color='#42A5F5', lw=1.5, ls='--', label='CE loss')
    axes[0].plot(epochs, lov_loss, color='#EF9A9A', lw=1.5, ls=':', label='Lovasz loss')
    axes[0].plot(epochs, dic_loss, color='#A5D6A7', lw=1.5, ls='-.', label='Dice loss')
    axes[0].axvline(best_epoch, color='gold', lw=1.5, ls='--')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss Components'); axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, [lr * 1e5 for lr in lrs], color='#EF9A9A', lw=2)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Learning rate')
    axes[1].set_title('Learning Rate Schedule  (Encoder group)')
    axes[1].grid(alpha=0.3)
    fig.suptitle('SevFuse training loss and learning rate', fontsize=13, fontweight='bold')
    fig.tight_layout(); save(fig, '02_training_loss.png')

    pc_iou  = [v * 100 for v in test_m['per_class_iou']]
    pc_dice = [v * 100 for v in test_m['per_class_dice']]
    pc_f1   = [v * 100 for v in test_m['per_class_f1']]
    pc_acc  = [v * 100 for v in test_m['per_class_acc']]
    x = np.arange(NUM_CLASSES); w = 0.26

    fig, axes = plt.subplots(2, 1, figsize=(15, 12))
    fig.suptitle(
        f'SevFuse per-class test metrics\n'
        f'mIoU={test_m["mIoU"]*100:.2f}%  Disease-mIoU={test_m["disease_mIoU"]*100:.2f}%  '
        f'mDice={test_m["mDice"]*100:.2f}%  Acc={test_m["pixel_acc"]*100:.2f}%',
        fontsize=13, fontweight='bold')

    ax = axes[0]
    b1 = ax.bar(x - w, pc_iou,  w, color=COLORS, alpha=0.95, edgecolor='w', lw=0.5)
    b2 = ax.bar(x,     pc_dice, w, color=COLORS, alpha=0.65, edgecolor='w', lw=0.5, hatch='//')
    b3 = ax.bar(x + w, pc_f1,   w, color=COLORS, alpha=0.45, edgecolor='w', lw=0.5, hatch='xx')
    for bar, val in zip(b1, pc_iou):
        if val > 0.5:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    ax.axhline(test_m['mIoU']*100, color='#2196F3', lw=2, ls='--',
               label=f'mIoU={test_m["mIoU"]*100:.1f}%')
    ax.axhline(test_m['disease_mIoU']*100, color='#F44336', lw=2, ls=':',
               label=f'Disease mIoU={test_m["disease_mIoU"]*100:.1f}%')
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace('_', '\n') for c in CLASSES], fontsize=8.5)
    ax.set_ylabel('Score (%)'); ax.set_title('IoU / Dice / F1 per Class')
    ax.set_ylim(0, 115); ax.grid(axis='y', alpha=0.3)
    ax.legend(handles=[
        mpatches.Patch(color='#9E9E9E', label='Background'),
        mpatches.Patch(color='#FF8C00', label='Potato'),
        mpatches.Patch(color='#E74C3C', label='Tomato'),
        mpatches.Patch(fill=False, label='Solid=IoU'),
        mpatches.Patch(fill=False, hatch='//', label='Hatch=Dice'),
        mpatches.Patch(fill=False, hatch='xx', label='Cross=F1'),
        mlines.Line2D([0],[0], color='#2196F3', lw=2, ls='--',
                      label=f'mIoU={test_m["mIoU"]*100:.1f}%'),
        mlines.Line2D([0],[0], color='#F44336', lw=2, ls=':',
                      label=f'Disease mIoU={test_m["disease_mIoU"]*100:.1f}%'),
    ], loc='upper right', fontsize=7.5, ncol=2)

    ax2 = axes[1]
    bars = ax2.bar(x, pc_acc, 0.5, color=COLORS, alpha=0.88, edgecolor='w', lw=0.5)
    for bar, val in zip(bars, pc_acc):
        if val > 0.5:
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f'{val:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    ax2.axhline(test_m['mAcc']*100, color='#9C27B0', lw=2, ls='--',
                label=f'mAcc={test_m["mAcc"]*100:.1f}%')
    ax2.set_xticks(x); ax2.set_xticklabels([c.replace('_', '\n') for c in CLASSES], fontsize=8.5)
    ax2.set_ylabel('Accuracy (%)'); ax2.set_title('Per-Class Accuracy')
    ax2.set_ylim(0, 115); ax2.legend(fontsize=9); ax2.grid(axis='y', alpha=0.3)
    plt.tight_layout(); save(fig, '03_best_checkpoint_per_class.png')

    n_ep  = len(rows)
    hmap  = np.zeros((NUM_CLASSES, n_ep))
    for ei, r in enumerate(rows):
        for ci, cls in enumerate(CLASSES):
            hmap[ci, ei] = r.get(f'val_IoU_{cls}', 0) * 100

    xl = [str(epochs[i]) if i % max(1, n_ep//10) == 0 else '' for i in range(n_ep)]
    fig, ax = plt.subplots(figsize=(16, 6))
    im = ax.imshow(hmap, aspect='auto', cmap='RdYlGn', vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, label='IoU (%)', shrink=0.8)
    ax.set_xticks(range(n_ep)); ax.set_xticklabels(xl, fontsize=8, rotation=45, ha='right')
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASSES, fontsize=9)
    ax.set_xlabel('Epoch'); ax.set_title('Per-Class IoU Evolution - SevFuse', fontsize=12, fontweight='bold')
    best_idx = next((i for i, r in enumerate(rows) if r['epoch'] == best_epoch), 0)
    ax.axvline(best_idx, color='gold', lw=2.5, label=f'Best @ epoch {best_epoch}')
    ax.legend(fontsize=9)
    for ci in range(NUM_CLASSES):
        for ei in range(n_ep):
            if hmap[ci, ei] > 15:
                ax.text(ei, ci, f'{hmap[ci,ei]:.0f}', ha='center', va='center',
                        fontsize=6.5, color='black', fontweight='bold')
    plt.tight_layout(); save(fig, '04_per_class_iou_heatmap.png')

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis('off')
    col_labels = ['Class', 'Type', 'IoU (%)', 'Dice (%)', 'F1 (%)', 'Acc (%)']
    tdata = []
    for i, cls in enumerate(CLASSES):
        ctype = 'BG' if i == 0 else ('Potato' if 'potato' in cls else 'Tomato')
        tdata.append([cls, ctype,
                      f'{pc_iou[i]:.2f}', f'{pc_dice[i]:.2f}',
                      f'{pc_f1[i]:.2f}',  f'{pc_acc[i]:.2f}'])
    tdata.append(['--- SUMMARY ---','','','','',''])
    tdata.append(['mIoU (all)','ALL',    f'{test_m["mIoU"]*100:.2f}','','',''])
    tdata.append(['Disease mIoU','Dis',  f'{test_m["disease_mIoU"]*100:.2f}','','',''])
    tdata.append(['mDice','ALL',         '',f'{test_m["mDice"]*100:.2f}','',''])
    tdata.append(['Overall Acc','ALL',   '','','',f'{test_m["pixel_acc"]*100:.2f}'])
    tbl = ax.table(cellText=tdata, colLabels=col_labels, cellLoc='center', loc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1.2, 1.6)
    tc = {'BG':'#E0E0E0','Potato':'#FFE0B2','Tomato':'#FFCDD2','ALL':'#F5F5F5','Dis':'#F5F5F5','':  '#FAFAFA'}
    for j in range(len(col_labels)):
        tbl[0,j].set_facecolor('#1565C0'); tbl[0,j].set_text_props(color='white', fontweight='bold')
    for i, row in enumerate(tdata):
        for j in range(len(col_labels)):
            tbl[i+1,j].set_facecolor(tc.get(row[1],'#FAFAFA'))
    ax.set_title(f'SevFuse test results  |  Best epoch {best_epoch}  |  mIoU={test_m["mIoU"]*100:.2f}%',
                 fontsize=11, fontweight='bold', pad=20)
    plt.tight_layout(); save(fig, '05_results_summary_table.png')

    # Plot 6 compares the held-out test results from both selected checkpoints.
    segnext_report = _RESULTS_ROOT / 'segnext_weighted_bnupdate_200' / 'test_metrics.json'
    if segnext_report.exists():
        try:
            with open(segnext_report, encoding='utf-8') as f: sn_payload=json.load(f)
            sn_test=sn_payload.get('test', sn_payload)
            sn_iou=[v*100 for v in sn_test['per_class_iou']]; sv_iou=pc_iou
            x=np.arange(NUM_CLASSES); bw=.38
            fig,ax=plt.subplots(figsize=(15,6))
            b1=ax.bar(x-bw/2,sn_iou,bw,color='#1565C0',alpha=.85,label='SegNeXt')
            b2=ax.bar(x+bw/2,sv_iou,bw,color='#C62828',alpha=.85,label='SevFuse')
            for bars,vals in ((b1,sn_iou),(b2,sv_iou)):
                for bar,val in zip(bars,vals):
                    if val>1: ax.text(bar.get_x()+bar.get_width()/2,val+.5,f'{val:.1f}',ha='center',fontsize=7)
            sn_miou=sn_test['mIoU']*100; sv_miou=test_m['mIoU']*100; delta=sv_miou-sn_miou
            ax.axhline(sn_miou,color='#1565C0',lw=1.5,ls='--',label=f'SegNeXt test mIoU={sn_miou:.2f}%')
            ax.axhline(sv_miou,color='#C62828',lw=1.5,ls='--',label=f'SevFuse test mIoU={sv_miou:.2f}%')
            ax.set_xticks(x); ax.set_xticklabels([c.replace('_','\n') for c in CLASSES],fontsize=8)
            ax.set_ylabel('Test IoU (%)'); ax.set_ylim(0,115); ax.grid(axis='y',alpha=.3)
            ax.set_title(f'Per-class held-out test IoU - SevFuse vs SegNeXt\nDelta mIoU: {delta:+.2f} points',fontweight='bold')
            ax.legend(fontsize=9); fig.tight_layout(); save(fig,'06_segnext_vs_sevfuse_comparison.png')
        except Exception as e: print(f'  [Warning] Could not generate test comparison plot: {e}')
    else:
        print(f'  [Info] SegNeXt test report not found at {segnext_report} - skipping comparison plot')


# ===========================================================================
# Entry Point
# ===========================================================================
def get_args():
    p = argparse.ArgumentParser(description='SevFuse segmentation training and evaluation')
    p.add_argument('--epochs',           type=int,   default=200)
    p.add_argument('--batch_size',        type=int,   default=2)
    p.add_argument('--lr',                type=float, default=6e-4,
                   help='Decoder LR (default 6e-4 for frozen-encoder training).')
    p.add_argument('--lr_decoder_mult', type=float, default=1.0)
    p.add_argument('--encoder_lr', type=float, default=1e-5)
    p.add_argument('--unfreeze_interval', type=int, default=5)
    p.add_argument('--encoder_grad_clip', type=float, default=0.1)
    p.add_argument('--stage1_epochs', type=int, default=5, help='Short segmentation warm-up before auxiliary losses ramp in.')
    p.add_argument('--aux_ramp_epochs', type=int, default=5,
                   help='Epochs to ramp auxiliary losses to configured weights.')
    p.add_argument('--weight_decay',      type=float, default=0.01)
    p.add_argument('--grad_clip',         type=float, default=1.0)
    p.add_argument('--workers',           type=int,   default=4)
    p.add_argument('--warmup_iters',      type=int,   default=1500)
    p.add_argument('--patience',          type=int,   default=35)
    p.add_argument('--resume', action='store_true',
                   help='Continue model weights from results/<run_name>/checkpoints/last.pth.')
    p.add_argument('--init_from', type=str, default=None,
                   help='Warm-start weights from a checkpoint with a fresh optimizer and LR schedule.')
    p.add_argument('--crop_size',         type=int,   default=512)
    p.add_argument('--embed_dim',         type=int,   default=256)
    p.add_argument('--backbone',          type=str,   default='mscan_l',
                   choices=['mscan_l', 'convnextv2_base'])
    p.add_argument('--light', action='store_true', default=True,
                   help='Light decoder: skip LAAA, smaller channels [256,128,64,32]. '
                        'Measured decoder is about 5.83M parameters. RECOMMENDED.')
    # Encoder freezing
    p.add_argument('--unfreeze_encoder',  action='store_true',
                   help='Train encoder+decoder jointly from start (default: encoder frozen).')
    p.add_argument('--unfreeze_at', type=int, default=5,
                   help='Epoch to unfreeze encoder for fine-tuning. 0=never unfreeze. '
                        'Only used when encoder is frozen (default).')
    # Loss weights
    p.add_argument('--lambda_lovasz',     type=float, default=0.5)
    p.add_argument('--lambda_dice',       type=float, default=0.5)
    p.add_argument('--lambda_sev',        type=float, default=0.10)
    p.add_argument('--lambda_aux',        type=float, default=0.15)
    p.add_argument('--lambda_bdry',       type=float, default=0.05)
    p.add_argument('--no_boundary',       action='store_true')
    p.add_argument('--label_smoothing',   type=float, default=0.0)
    p.add_argument('--no_weighted_sampler', action='store_true',
                   help='Use plain random shuffle instead of WeightedRandomSampler.')
    p.add_argument('--sampler_power', type=float, default=1.0,
                   help='Temper sampler weights by this exponent; 0.5 is milder, 0 disables reweighting.')
    p.add_argument('--class_weight_strength', type=float, default=0.0,
                   help='CE class-weight strength. 0 preserves the best completed SevFuse recipe; sampler remains active.')
    # Misc
    p.add_argument('--seed',              type=int,   default=42)
    p.add_argument('--run_name', type=str, default='Final_test_report_Sevfuse_system200')
    return p.parse_args()


if __name__ == '__main__':
    args = get_args()
    enc_mode = 'JOINT' if args.unfreeze_encoder else f'FROZEN (unfreeze@{args.unfreeze_at})'
    dec_mode = 'LIGHT (no LAAA, [256,128,64,32])' if args.light else 'FULL (LAAA + [768,480,192,96])'
    print(f'\n{"="*60}')
    print('  SevFuse segmentation training')
    print(f'  Backbone    : {args.backbone}')
    print(f'  Decoder     : {dec_mode}')
    print(f'  Encoder     : {enc_mode}')
    print(f'  Decoder LR  : {args.lr}')
    print(f'  Epochs      : {args.epochs}  |  Batch : {args.batch_size}  |  Seed : {args.seed}')
    print(f'  Patience    : {args.patience}  |  Warmup : {args.warmup_iters} iters')
    print(f'  CE class wt : train-mask weighting strength {args.class_weight_strength:.2f}')
    print(f'  Sampler     : {"Random" if args.no_weighted_sampler else "WeightedRandom"}')
    print(f'  AMP         : DISABLED (full float32)')
    print(f'  Results     : {_RESULTS_ROOT / args.run_name}')
    print(f'{"="*60}\n')
    train(args)
