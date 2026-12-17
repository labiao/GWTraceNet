"""Image and mask geometric transforms for Great Wall segmentation."""

import numbers
import random

import numpy as np
from PIL import Image, ImageOps


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, mask):
        if mask is not None:
            assert img.size == mask.size
        for transform in self.transforms:
            img, mask = transform(img, mask)
        return img, mask


class RandomCrop:
    """Take a random square crop, padding with ignore_index if needed."""

    def __init__(self, size=512, ignore_index=2, nopad=True):
        if isinstance(size, numbers.Number):
            self.size = (int(size), int(size))
        else:
            self.size = tuple(size)
        self.ignore_index = ignore_index
        self.nopad = nopad
        self.pad_color = (0, 0, 0)

    def __call__(self, img, mask, centroid=None):
        assert img.size == mask.size
        w, h = img.size
        th, tw = self.size
        if w == tw and h == th:
            return img, mask

        if self.nopad:
            if th > h or tw > w:
                shorter_side = min(w, h)
                th, tw = shorter_side, shorter_side
        else:
            pad_h = (th - h) // 2 + 1 if th > h else 0
            pad_w = (tw - w) // 2 + 1 if tw > w else 0
            if pad_h or pad_w:
                border = (pad_w, pad_h, pad_w, pad_h)
                img = ImageOps.expand(img, border=border, fill=self.pad_color)
                mask = ImageOps.expand(mask, border=border, fill=self.ignore_index)
                w, h = img.size

        if centroid is not None:
            c_x, c_y = centroid
            x1 = min(w - tw, max(0, random.randint(c_x - tw, c_x)))
            y1 = min(h - th, max(0, random.randint(c_y - th, c_y)))
        else:
            x1 = 0 if w == tw else random.randint(0, w - tw)
            y1 = 0 if h == th else random.randint(0, h - th)

        box = (x1, y1, x1 + tw, y1 + th)
        return img.crop(box), mask.crop(box)


class Resize:
    def __init__(self, size=(504, 504)):
        self.size = tuple(size)

    def __call__(self, img, mask):
        resized_img = img.resize(self.size, Image.BICUBIC)
        if mask is None:
            return resized_img, None
        assert img.size == mask.size
        return resized_img, mask.resize(self.size, Image.NEAREST)


class RandomScale:
    def __init__(self, scale_list=(0.5, 0.75, 1.0, 1.25, 1.5), mode="value"):
        self.scale_list = list(scale_list)
        self.mode = mode

    def __call__(self, img, mask):
        ow, oh = img.size
        if self.mode == "value":
            scale = float(np.random.choice(self.scale_list, 1)[0])
        elif self.mode == "range":
            scale = random.uniform(self.scale_list[0], self.scale_list[-1])
        else:
            scale = 1.0
        w = max(int(scale * ow), 1)
        h = max(int(scale * oh), 1)
        return img.resize((w, h), Image.BICUBIC), mask.resize((w, h), Image.NEAREST)


class SmartCropV1:
    def __init__(self, crop_size=504, max_ratio=0.75, ignore_index=2, nopad=False):
        self.crop_size = crop_size
        self.max_ratio = max_ratio
        self.ignore_index = ignore_index
        self.crop = RandomCrop(crop_size, ignore_index=ignore_index, nopad=nopad)

    def __call__(self, img, mask):
        assert img.size == mask.size
        count = 0
        while True:
            img_crop, mask_crop = self.crop(img.copy(), mask.copy())
            count += 1
            labels, counts = np.unique(np.asarray(mask_crop), return_counts=True)
            counts = counts[labels != self.ignore_index]
            if len(counts) > 1 and np.max(counts) / np.sum(counts) < self.max_ratio:
                break
            if count > 10:
                break
        return img_crop, mask_crop
