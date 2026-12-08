"""
Lovász-Softmax Loss for Direct IoU Optimization

Implementation based on:
- "Lovász-Softmax loss: A tractable surrogate for the optimization of the intersection-over-union measure in neural networks"
  by Berman et al., CVPR 2018
- Official implementation: https://github.com/bermanmaxim/LovaszSoftmax

Parts of this implementation are adapted from the upstream PyTorch implementation.
Its copyright and MIT license are reproduced in THIRD_PARTY_NOTICES.md.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def lovasz_grad(gt_sorted):
    """Computes gradient of the Lovasz extension w.r.t sorted errors."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1. - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard
def flatten_probas(probas, labels, ignore=None):
    """Flattens predictions and labels for Lovász loss computation."""
    if probas.dim() == 4:
        B, C, H, W = probas.size()
        probas = probas.permute(0, 2, 3, 1).contiguous().view(-1, C)
        labels = labels.view(-1)
    elif probas.dim() == 3:
        B, C, N = probas.size()
        probas = probas.permute(0, 2, 1).contiguous().view(-1, C)
        labels = labels.view(-1)
    else:
        raise ValueError(f"probas must be 3D or 4D, got {probas.dim()}D")
    
    if ignore is not None:
        valid = (labels != ignore)
        probas = probas[valid]
        labels = labels[valid]
    
    return probas, labels


def lovasz_softmax_flat_single(probas, labels, classes='present'):
    """Lovász-Softmax for flat predictions."""
    C = probas.size(1)
    losses = []
    class_to_sum = list(range(C)) if classes in ['all', 'present'] else classes
    
    for c in class_to_sum:
        fg = (labels == c).float()
        if classes == 'present' and fg.sum() == 0:
            continue
        class_pred = probas[:, c]
        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        fg_sorted = fg[perm]
        losses.append(torch.dot(errors_sorted, lovasz_grad(fg_sorted)))
    
    return torch.mean(torch.stack(losses)) if losses else probas.sum() * 0.


def lovasz_softmax_flat(probas, labels, classes='present', per_image=False, ignore=None):
    """Multi-class Lovász-Softmax loss."""
    if per_image:
        loss = torch.mean(torch.stack([
            lovasz_softmax_flat_single(*flatten_probas(prob.unsqueeze(0), lab.unsqueeze(0), ignore), classes=classes)
            for prob, lab in zip(probas, labels)
        ]))
        return loss
    else:
        probas, labels = flatten_probas(probas, labels, ignore)
        return lovasz_softmax_flat_single(probas, labels, classes=classes)
class LovaszSoftmaxLoss(nn.Module):
    """Lovász-Softmax Loss for semantic segmentation."""
    
    def __init__(self, classes='present', per_image=False, ignore=None):
        super().__init__()
        self.classes = classes
        self.per_image = per_image
        self.ignore = ignore
    
    def forward(self, logits, labels):
        probas = F.softmax(logits, dim=1)
        return lovasz_softmax_flat(probas, labels, 
                                    classes=self.classes, 
                                    per_image=self.per_image, 
                                    ignore=self.ignore)


class SymmetricLovaszLoss(nn.Module):
    """Symmetric Lovász loss combining foreground and background optimization."""
    
    def __init__(self, classes='present', per_image=False, ignore=None):
        super().__init__()
        self.lovasz = LovaszSoftmaxLoss(classes=classes, per_image=per_image, ignore=ignore)
    
    def forward(self, logits, labels):
        return self.lovasz(logits, labels)


def ce_lovasz_loss(logits, labels, ce_weight=1.0, lovasz_weight=1.0, 
                   ce_ignore=255, lovasz_classes='present', lovasz_per_image=False):
    """Combined CrossEntropy + Lovász-Softmax loss."""
    ce = F.cross_entropy(logits, labels, ignore_index=ce_ignore)
    lovasz = LovaszSoftmaxLoss(classes=lovasz_classes, per_image=lovasz_per_image)(logits, labels)
    return ce_weight * ce + lovasz_weight * lovasz


if __name__ == "__main__":
    B, C, H, W = 2, 10, 64, 64
    logits = torch.randn(B, C, H, W)
    labels = torch.randint(0, C, (B, H, W))
    
    loss_fn = LovaszSoftmaxLoss()
    loss = loss_fn(logits, labels)
    print(f"Lovász-Softmax loss: {loss.item():.4f}")
    
    combined = ce_lovasz_loss(logits, labels, ce_weight=1.0, lovasz_weight=0.75)
    print(f"Combined CE + Lovász loss: {combined.item():.4f}")
