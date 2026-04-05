# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Verify that every label file has a corresponding image file.

Identifies orphaned label files (.txt) that have no matching image (.tif)
and optionally deletes them. Useful for cleaning datasets after augmentation
or manual annotation edits.
"""

import argparse
import os


def verify_and_clean(images_dir, labels_dir, dry_run=False):
    """Find and optionally delete label files without matching images."""
    tif_files = {os.path.splitext(f)[0] for f in os.listdir(images_dir) if f.endswith('.tif')}
    txt_files = {os.path.splitext(f)[0] for f in os.listdir(labels_dir) if f.endswith('.txt')}

    orphaned = txt_files - tif_files

    if not orphaned:
        print("All label files have matching images.")
        return

    for txt_file in orphaned:
        txt_file_path = os.path.join(labels_dir, txt_file + '.txt')
        if dry_run:
            print(f"Would delete: {txt_file_path}")
        else:
            os.remove(txt_file_path)
            print(f"Deleted: {txt_file_path}")

    action = "Would delete" if dry_run else "Deleted"
    print(f"{action} {len(orphaned)} orphaned label files.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Verify image-label file pairs and remove orphans')
    parser.add_argument('--images-dir', required=True, help='Directory containing image files')
    parser.add_argument('--labels-dir', required=True, help='Directory containing label files')
    parser.add_argument('--dry-run', action='store_true', help='Preview deletions without removing files')
    args = parser.parse_args()

    verify_and_clean(args.images_dir, args.labels_dir, args.dry_run)