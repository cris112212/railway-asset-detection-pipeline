# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Split image and label datasets into training and validation sets.

Uses scikit-learn's train_test_split to randomly divide the dataset,
moving both image files (.tif) and their corresponding label files (.txt)
into separate train and validation directories.
"""

import argparse
import os
import shutil
from sklearn.model_selection import train_test_split


def move_files(files, src_dir, dst_dir):
    """Move a list of files from source to destination directory."""
    os.makedirs(dst_dir, exist_ok=True)
    for file in files:
        src_path = os.path.join(src_dir, file)
        if not os.path.exists(src_path):
            continue
        dst_path = os.path.join(dst_dir, file)
        shutil.move(src_path, dst_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Split dataset into train and validation sets')
    parser.add_argument('--image-dir', required=True, help='Directory containing training images')
    parser.add_argument('--bbox-dir', required=True, help='Directory containing label files')
    parser.add_argument('--image-val-dir', required=True, help='Output directory for validation images')
    parser.add_argument('--bbox-val-dir', required=True, help='Output directory for validation labels')
    parser.add_argument('--val-size', type=float, default=0.3, help='Validation set proportion (default: 0.3)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    args = parser.parse_args()

    all_images = [os.path.splitext(f)[0] for f in os.listdir(args.image_dir) if f.endswith('.tif')]
    train_images, val_images = train_test_split(all_images, test_size=args.val_size, random_state=args.seed)

    move_files([f + '.tif' for f in train_images], args.image_dir, args.image_dir)
    move_files([f + '.txt' for f in train_images], args.bbox_dir, args.bbox_dir)
    move_files([f + '.tif' for f in val_images], args.image_dir, args.image_val_dir)
    move_files([f + '.txt' for f in val_images], args.bbox_dir, args.bbox_val_dir)

    print(f"Moved {len(train_images)} files to the training set.")
    print(f"Moved {len(val_images)} files to the validation set.")