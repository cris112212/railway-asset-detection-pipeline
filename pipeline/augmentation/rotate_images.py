# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Rotate training images at fixed angle increments with bounding box coordinate transform.

Rotates each image by N-degree steps (0 to 360), expands the canvas to fit
the rotated image, resizes to 640x640, and transforms the YOLO-format
bounding box coordinates to match the new orientation.
"""

import argparse
import math
from PIL import Image
import numpy as np
import os


def rotate_point(cx, cy, angle, px, py):
    """Rotate a point around a given center by a given angle (radians)."""
    s, c = math.sin(angle), math.cos(angle)
    px -= cx
    py -= cy
    xnew = px * c - py * s
    ynew = px * s + py * c
    px = xnew + cx
    py = ynew + cy
    return px, py


def get_rotated_image_size(w, h, angle):
    """Calculate the canvas size after rotation with expansion."""
    radians = math.radians(angle)
    sin_angle = abs(math.sin(radians))
    cos_angle = abs(math.cos(radians))
    new_w = int(h * sin_angle + w * cos_angle)
    new_h = int(h * cos_angle + w * sin_angle)
    return new_w, new_h


def rotate_bbox(bbox, angle, original_size):
    """Rotate bounding box corner coordinates and return the axis-aligned enclosing box."""
    cx, cy, w, h = bbox
    angle_rad = math.radians(angle)
    points = np.array([
        [cx - w / 2, cy - h / 2],
        [cx + w / 2, cy - h / 2],
        [cx + w / 2, cy + h / 2],
        [cx - w / 2, cy + h / 2]
    ])
    new_points = np.array([
        rotate_point(original_size / 2, original_size / 2, angle_rad, *point)
        for point in points
    ])
    min_x, min_y = new_points.min(axis=0)
    max_x, max_y = new_points.max(axis=0)
    new_w = max_x - min_x
    new_h = max_y - min_y
    new_cx = min_x + new_w / 2
    new_cy = min_y + new_h / 2
    return new_cx, new_cy, new_w, new_h


def save_rotated_images_bboxes(image_path, bboxes, image_output_folder, bbox_output_folder, angle_step):
    """Rotate an image at each angle step and save with transformed bounding boxes."""
    image = Image.open(image_path)
    original_image_name = os.path.splitext(os.path.basename(image_path))[0]
    original_w, original_h = image.size

    for i, angle in enumerate(range(0, 360, angle_step)):
        new_img_w, new_img_h = get_rotated_image_size(original_w, original_h, angle)
        rotated_image = image.rotate(angle, expand=True)
        rotated_image_new = rotated_image.resize((640, 640))
        rotated_image_path = os.path.join(image_output_folder, f"{original_image_name}_rotated_{angle}.tif")
        rotated_image_new.save(rotated_image_path, format='TIFF')

        if not bboxes:
            continue

        offset_x = (new_img_w - original_w) / 2
        offset_y = (new_img_h - original_h) / 2
        bbox_file_path = os.path.join(bbox_output_folder, f"{original_image_name}_rotated_{angle}.txt")
        with open(bbox_file_path, 'w') as file:
            for bbox in bboxes:
                class_id, cx, cy, w, h = bbox
                cx, cy, w, h = cx * original_w, cy * original_h, w * original_w, h * original_h
                new_cx, new_cy, new_w, new_h = rotate_bbox((cx, cy, w, h), -angle, original_w)
                new_cx += offset_x
                new_cy += offset_y
                x1, y1 = new_cx - new_w / 2, new_cy - new_h / 2
                x2, y2 = new_cx + new_w / 2, new_cy + new_h / 2
                w = x2 - x1
                h = y2 - y1
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                file.write(f"{int(class_id)} {cx / new_img_w} {cy / new_img_h} {w / new_img_w} {h / new_img_h}\n")


def read_bboxes_from_file(file_path):
    """Read YOLO-format bounding boxes from a text file."""
    with open(file_path, 'r') as file:
        bboxes = [list(map(float, line.strip().split())) for line in file]
    return bboxes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Rotate images with bounding box coordinate transform')
    parser.add_argument('--image-dir', required=True, help='Directory containing training images')
    parser.add_argument('--bbox-dir', required=True, help='Directory containing YOLO-format label files')
    parser.add_argument('--output-image-dir', required=True, help='Output directory for rotated images')
    parser.add_argument('--output-bbox-dir', required=True, help='Output directory for rotated labels')
    parser.add_argument('--angle', type=int, default=10, help='Rotation step in degrees (default: 10)')
    args = parser.parse_args()

    os.makedirs(args.output_image_dir, exist_ok=True)
    os.makedirs(args.output_bbox_dir, exist_ok=True)

    for filename in os.listdir(args.image_dir):
        if filename.endswith('.tif'):
            image_path = os.path.join(args.image_dir, filename)
            bbox_file_path = os.path.join(args.bbox_dir, os.path.splitext(filename)[0] + '.txt')
            bboxes = []
            if os.path.exists(bbox_file_path):
                bboxes = read_bboxes_from_file(bbox_file_path)
            save_rotated_images_bboxes(image_path, bboxes, args.output_image_dir, args.output_bbox_dir, args.angle)
        else:
            print(f"Skipping {filename}, not a .tif file.")