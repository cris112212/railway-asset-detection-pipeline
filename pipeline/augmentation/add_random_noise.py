# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Add random Gaussian noise to regions outside bounding boxes.

Generates augmented training images by replacing background pixels
(outside annotated bounding boxes) with random noise, while preserving
the object regions intact. The corresponding label files are duplicated
for the augmented images.
"""

import argparse
from PIL import Image
import numpy as np
import os
import shutil


def load_bboxes(txt_file_path):
    """Load YOLO-format bounding boxes from a text file."""
    with open(txt_file_path, 'r') as file:
        bboxes = [list(map(float, line.strip().split())) for line in file.readlines()]
    return [bbox[1:] for bbox in bboxes]


def create_bbox_mask(image_size, bboxes):
    """Create a binary mask marking bounding box regions as True."""
    mask = np.zeros((image_size[1], image_size[0]), dtype=bool)
    for bbox in bboxes:
        cx, cy, w, h = bbox
        x1 = int((cx - w / 2) * image_size[0])
        y1 = int((cy - h / 2) * image_size[1])
        x2 = int((cx + w / 2) * image_size[0])
        y2 = int((cy + h / 2) * image_size[1])
        mask[y1:y2, x1:x2] = True
    return mask


def apply_random_noise(image, mask):
    """Apply Gaussian noise to image pixels outside the bounding box mask."""
    noise = np.random.normal(128, 37, (image.height, image.width, 3)).astype(np.uint8)
    noise = np.clip(noise, 0, 255)
    if image.mode == 'RGBA':
        image = image.convert('RGB')
    image_array = np.array(image)
    inverted_mask = ~mask
    for c in range(3):
        image_array[:, :, c][inverted_mask] = noise[:, :, c][inverted_mask]
    return Image.fromarray(image_array)


def process_images_and_bboxes(image_dir, bbox_dir):
    """Process all images in a directory, applying noise augmentation."""
    for filename in os.listdir(image_dir):
        if filename.endswith('.tif'):
            base_name = filename[:-4]
            image_path = os.path.join(image_dir, filename)
            bbox_file_path = os.path.join(bbox_dir, base_name + '.txt')

            if os.path.exists(bbox_file_path):
                bboxes = load_bboxes(bbox_file_path)
                image = Image.open(image_path)
                mask = create_bbox_mask(image.size, bboxes)
                image_with_noise = apply_random_noise(image, mask)

                output_image_path = os.path.join(image_dir, base_name + '_random_noise.tif')
                output_bbox_path = os.path.join(bbox_dir, base_name + '_random_noise.txt')

                image_with_noise.save(output_image_path)
                shutil.copyfile(bbox_file_path, output_bbox_path)
                print(f"Processed and saved: {output_image_path} and {output_bbox_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Add random noise outside bounding box regions')
    parser.add_argument('--image-dir', required=True, help='Directory containing training images')
    parser.add_argument('--bbox-dir', required=True, help='Directory containing YOLO-format label files')
    args = parser.parse_args()

    process_images_and_bboxes(args.image_dir, args.bbox_dir)