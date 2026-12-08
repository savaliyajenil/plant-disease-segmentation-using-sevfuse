"""Frozen SegNeXt-style augmentation shared by the final model runs."""
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from mmseg.datasets.pipelines import PhotoMetricDistortion


class SegNeXtStyleTrainTransform:
    """Random scale 0.5-2, category-aware crop, flip, PhotoMetricDistortion."""
    def __init__(self, crop=512, cat_max_ratio=.75):
        self.crop = crop
        self.cat_max_ratio = cat_max_ratio
        major = int(A.__version__.split('.')[0])
        fill = (dict(fill=0, fill_mask=255) if major >= 2 else
                dict(border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=255))
        self.scale_pad = A.Compose([
            A.RandomScale(scale_limit=(-.5, 1.0), p=1.0),
            A.PadIfNeeded(min_height=crop, min_width=crop, p=1.0, **fill),
        ], is_check_shapes=False)
        self.photo = PhotoMetricDistortion()
        self.normalize = A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225), max_pixel_value=255.0)
        self.to_tensor = ToTensorV2()

    def __call__(self, image, mask):
        out = self.scale_pad(image=image, mask=mask)
        image, mask = out['image'], out['mask']
        h, w = mask.shape[:2]
        best = None
        for _ in range(10):
            y = np.random.randint(0, h-self.crop+1)
            x = np.random.randint(0, w-self.crop+1)
            crop_img = image[y:y+self.crop, x:x+self.crop]
            crop_mask = mask[y:y+self.crop, x:x+self.crop]
            valid = crop_mask[crop_mask != 255]
            best = (crop_img, crop_mask)
            if valid.size:
                _, counts = np.unique(valid, return_counts=True)
                if float(counts.max()) / float(valid.size) <= self.cat_max_ratio:
                    break
        image, mask = best
        if np.random.rand() < .5:
            image = cv2.flip(image, 1)
            mask = cv2.flip(mask, 1)
        # MMSegmentation's PhotoMetricDistortion expects BGR images.
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        bgr = self.photo(dict(img=bgr))['img']
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = self.normalize(image=image, mask=mask)
        out = self.to_tensor(image=out['image'], mask=out['mask'])
        return {'image': out['image'], 'mask': out['mask'].long()}
