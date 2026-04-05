# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Split large orthophoto images into fixed-size tiles for YOLOv9 training.

Divides each input image into a grid of non-overlapping tiles (default 640x640),
handling edge tiles by shifting them inward to maintain full tile dimensions.
"""

import argparse
import os
import math
from PIL import Image


def tile_image(image_path, output_directory, tile_size=640):
    """Split a single image into tiles and save them as TIFF files."""
    large_image = Image.open(image_path)
    img_width, img_height = large_image.size
    num_width_segs = math.ceil(img_width / tile_size)
    num_height_segs = math.ceil(img_height / tile_size)
    tif_file = os.path.basename(image_path)
    segments = []

    for i in range(num_height_segs):
        for j in range(num_width_segs):
            left = j * tile_size if (j + 1) * tile_size <= img_width else img_width - tile_size
            upper = i * tile_size if (i + 1) * tile_size <= img_height else img_height - tile_size
            right = left + tile_size
            lower = upper + tile_size
            segment = large_image.crop((left, upper, right, lower))
            segments.append(segment)

    for i, segment in enumerate(segments):
        filename = f"{os.path.splitext(tif_file)[0]}_segment_{i + 1}.tif"
        full_path = os.path.join(output_directory, filename)
        segment.save(full_path, "TIFF")

    print(f"Exported {len(segments)} segments for {tif_file} as TIF files.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Split large images into fixed-size tiles')
    parser.add_argument('--input-dir', required=True, help='Directory containing large TIF images')
    parser.add_argument('--output-dir', required=True, help='Output directory for image tiles')
    parser.add_argument('--tile-size', type=int, default=640, help='Tile size in pixels (default: 640)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    tif_files = [f for f in os.listdir(args.input_dir) if f.endswith('.tif')]

    for tif_file in tif_files:
        image_path = os.path.join(args.input_dir, tif_file)
        tile_image(image_path, args.output_dir, args.tile_size)

    print("Processing complete for all images.")