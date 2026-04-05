# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Batch inference on large orthophoto images with 640x640 tiling.

Processes all TIF/JPG images in a directory by resizing to 5120x5120,
splitting into 640x640 tiles, running YOLOv9 inference on each tile,
and saving aggregated bounding box predictions to text files.
"""

import argparse
import cv2
from PIL import Image
import numpy as np
from pathlib import Path
import logging
import itertools
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

IMG_WIDTH, IMG_HEIGHT = 5120, 5120
SEG_WIDTH, SEG_HEIGHT = 640, 640


def process_image(image_file, model, output_directory):
    """Run tiled inference on a single large image."""
    try:
        large_image = Image.open(image_file)
        original_width, original_height = large_image.size
        resized_image = large_image.resize((IMG_WIDTH, IMG_HEIGHT))
        scale_x = original_width / IMG_WIDTH
        scale_y = original_height / IMG_HEIGHT
        all_bboxes = []

        for i in range(0, IMG_HEIGHT, SEG_HEIGHT):
            for j in range(0, IMG_WIDTH, SEG_WIDTH):
                segment = resized_image.crop((j, i, j + SEG_WIDTH, i + SEG_HEIGHT))
                segment_cv = cv2.cvtColor(np.array(segment), cv2.COLOR_RGB2BGR)
                pred = model(segment_cv, imgsz=SEG_WIDTH)
                boxes = pred[0].boxes.xyxy.tolist()
                classes = pred[0].boxes.cls.tolist()
                conf = pred[0].boxes.conf.tolist()
                names = pred[0].names

                for (x1, y1, x2, y2), cls, conf_level in zip(boxes, classes, conf):
                    if conf_level >= 0.0:
                        all_bboxes.append((
                            names[cls],
                            x1 * scale_x + j * scale_x,
                            y1 * scale_y + i * scale_y,
                            x2 * scale_x + j * scale_x,
                            y2 * scale_y + i * scale_y,
                            conf_level,
                        ))

        save_predictions(image_file.stem, all_bboxes, output_directory)
        logging.info(f"Processed and saved predictions for {image_file.name}")

    except Exception as e:
        logging.error(f"Error processing {image_file.name}: {e}")


def save_predictions(filename, bboxes, output_directory):
    """Write bounding box predictions to a text file."""
    output_filepath = output_directory / (filename + '.txt')
    try:
        with open(output_filepath, 'w') as f:
            for cls, x1, y1, x2, y2, conf_level in bboxes:
                f.write(f"{cls} {x1} {y1} {x2} {y2} {conf_level}\n")
    except Exception as e:
        logging.error(f"Error saving predictions to {output_filepath}: {e}")


def main():
    parser = argparse.ArgumentParser(description='Batch YOLOv9 inference on large orthophoto images')
    parser.add_argument('--input-dir', required=True, help='Directory containing input images')
    parser.add_argument('--output-dir', required=True, help='Directory for prediction output files')
    parser.add_argument('--model', required=True, help='Path to trained model weights (.pt)')
    args = parser.parse_args()

    input_directory = Path(args.input_dir)
    output_directory = Path(args.output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)

    tif_files = input_directory.glob('*.tif')
    jpg_files = input_directory.glob('*.jpg')
    for image_file in itertools.chain(tif_files, jpg_files):
        process_image(image_file, model, output_directory)


if __name__ == "__main__":
    main()