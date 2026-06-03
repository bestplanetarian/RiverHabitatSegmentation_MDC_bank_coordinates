"""Substrate semantic segmentation dataset."""

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .segbase import SegmentationDataset


class SubstrateSegmentation(SegmentationDataset):
    NUM_CLASS = 5

    def __init__(self, root='../datasets/voc', split='train', mode=None, transform=None, **kwargs):
        super(SubstrateSegmentation, self).__init__(
            root,
            split,
            mode,
            transform,
            base_size=kwargs.get('base_size', 520),
            crop_size=kwargs.get('crop_size', 480),
        )

        repo_root = Path(__file__).resolve().parents[3]

        images_dir_arg = kwargs.get('images_dir')
        labels_dir_arg = kwargs.get('labels_dir')
        split_file_arg = kwargs.get('split_file')

        default_images = repo_root / 'test_images' / 'label_removed_images'
        default_labels = repo_root / 'test_images' / 'label_removed_labels'

        image_dir = Path(images_dir_arg).resolve() if images_dir_arg else default_images
        label_dir = Path(labels_dir_arg).resolve() if labels_dir_arg else default_labels

        self.images = []
        self.masks = []
        self._classes = [0, 1, 2, 3, 4]

        use_directory_listing = bool(images_dir_arg) and not split_file_arg
        names = self._resolve_filenames(repo_root, split, split_file_arg, image_dir, use_directory_listing)

        for name in names:
            image_path = image_dir / name
            if not image_path.is_file():
                continue

            self.images.append(str(image_path))

            if self.mode != 'test':
                mask_path = label_dir / name
                if not mask_path.is_file():
                    raise FileNotFoundError(f"Mask file not found for '{name}': {mask_path}")
                self.masks.append(str(mask_path))

        if self.mode != 'test' and len(self.images) != len(self.masks):
            raise RuntimeError('Mismatch between number of images and masks.')

        self.class_labels = self._precompute_class_labels() if self.mode != 'test' else [0] * len(self.images)
        print(f'Found {len(self.images)} images in {image_dir}')

    def _resolve_filenames(self, repo_root: Path, split: str, split_file_arg, image_dir: Path, use_directory_listing: bool = False):
        if split_file_arg:
            split_path = Path(split_file_arg).resolve()
            if not split_path.is_file():
                raise FileNotFoundError(f"split_file not found: {split_path}")
            with split_path.open('r', encoding='utf-8') as f:
                return [line.strip() for line in f if line.strip()]

        if use_directory_listing:
            valid_ext = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
            return [p.name for p in sorted(image_dir.iterdir()) if p.is_file() and p.suffix.lower() in valid_ext]

        split_dir = repo_root / 'text_file' / 'spliting'
        split_map = {
            'train': split_dir / 'train.txt',
            'val': split_dir / 'valid.txt',
            'test': split_dir / 'valid.txt',
        }

        split_file = split_map.get(split)
        if split_file and split_file.is_file():
            with split_file.open('r', encoding='utf-8') as f:
                return [line.strip() for line in f if line.strip()]

        valid_ext = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
        return [p.name for p in sorted(image_dir.iterdir()) if p.is_file() and p.suffix.lower() in valid_ext]

    def __getitem__(self, index):
        img = Image.open(self.images[index])
        if self.mode == 'test':
            img = self._img_transform(img)
            if self.transform is not None:
                img = self.transform(img)
            return img, os.path.basename(self.images[index])

        mask = Image.open(self.masks[index])
        if self.mode == 'train':
            img, mask = self._sync_transform(img, mask)
        elif self.mode == 'val':
            img, mask = self._val_sync_transform(img, mask)
        else:
            assert self.mode == 'testval'
            img, mask = self._img_transform(img), self._mask_transform(mask)

        if self.transform is not None:
            img = self.transform(img)

        return img, mask, os.path.basename(self.images[index])

    def _precompute_class_labels(self):
        labels = []
        for mask_path in self.masks:
            mask = Image.open(mask_path)
            mask = self._mask_transform(mask)
            if (mask == 1).any():
                labels.append(1)
            elif (mask == 2).any():
                labels.append(2)
            elif (mask == 3).any():
                labels.append(3)
            elif (mask == 4).any():
                labels.append(4)
            else:
                labels.append(0)
        return labels

    def get_class_labels(self):
        return self.class_labels

    def __len__(self):
        return len(self.images)

    def _mask_transform(self, mask):
        target = np.array(mask).astype('int32')
        target[target == 255] = -1
        return torch.from_numpy(target).long()

    @property
    def classes(self):
        return ('back', 'shadow', 'fine', 'boulder', 'rocky fine')


if __name__ == '__main__':
    dataset = SubstrateSegmentation()
