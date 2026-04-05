# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Visualize detection results by drawing bounding boxes on orthophoto images.

Reads prediction text files and overlays bounding boxes with class labels
and confidence scores on the corresponding images, filtering by a
configurable confidence threshold.
"""

import argparse
from PIL import Image
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
import os

RECTANGLE_COLOR = (255, 0, 0)
RECTANGLE_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.9
FONT_THICKNESS = 2


def load_image(filepath):
    """Load an image file and convert to BGR format."""
    try:
        pil_image = Image.open(filepath)
        image = np.array(pil_image)
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    except IOError:
        print(f"Failed to load image: {filepath}")
        return None


def draw_bounding_boxes(image, bbox_file_path, conf_threshold):
    """Draw detection bounding boxes on an image. Returns the detection count."""
    num_detections = 0
    with open(bbox_file_path, 'r') as f:
        for line in f:
            cls, x1, y1, x2, y2, conf = line.strip().split()
            if float(conf) < conf_threshold:
                continue
            x1, y1, x2, y2 = map(int, map(float, [x1, y1, x2, y2]))
            cv2.rectangle(image, (x1, y1), (x2, y2), RECTANGLE_COLOR, RECTANGLE_THICKNESS)
            cv2.putText(image, f"{cls} {float(conf):.2f}", (x1, y1 - 10),
                        FONT, FONT_SCALE, RECTANGLE_COLOR, FONT_THICKNESS)
            num_detections += 1
    return num_detections


def process_images(image_directory, bbox_directory, conf_threshold):
    """Process all images in a directory and display annotated results."""
    for filepath in image_directory.glob('*.tif'):
        bbox_file_path = bbox_directory / (filepath.stem + '.txt')
        if not bbox_file_path.exists() or os.path.getsize(bbox_file_path) == 0:
            continue

        with open(bbox_file_path, 'r') as f:
            detections_above_threshold = any(
                float(line.split()[5]) >= conf_threshold for line in f
            )

        if not detections_above_threshold:
            continue

        image = load_image(filepath)
        if image is None:
            continue

        num_detections = draw_bounding_boxes(image, bbox_file_path, conf_threshold)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(12, 8))
        plt.imshow(image)
        plt.title(f"{filepath.name} - Detections: {num_detections}")
        plt.axis('off')
        plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize detection results on images')
    parser.add_argument('--image-dir', required=True, help='Directory containing source images')
    parser.add_argument('--bbox-dir', required=True, help='Directory containing prediction text files')
    parser.add_argument('--conf', type=float, default=0.4, help='Confidence threshold (default: 0.4)')
    args = parser.parse_args()

    process_images(Path(args.image_dir), Path(args.bbox_dir), args.conf)