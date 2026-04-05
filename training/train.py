# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Train a YOLOv9 model on a railway asset detection dataset.

Builds a YOLOv9c model from scratch and trains it using the Ultralytics
framework with configurable dataset path, save directory, and hyperparameters.
"""

import argparse
import torch
from ultralytics import YOLO


def run_training(dataset, save_dir, save_name, epochs, batch_size, patience, dropout):
    """Run YOLOv9 training with the specified configuration."""
    print(f"CUDA devices: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = YOLO("yolov9c.yaml")

    results = model.train(
        data=dataset,
        batch=batch_size,
        epochs=epochs,
        patience=patience,
        project=save_dir,
        name=save_name,
        dropout=dropout,
    )
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train YOLOv9 on railway asset dataset')
    parser.add_argument('--dataset', required=True, help='Path to dataset.yaml configuration file')
    parser.add_argument('--save-dir', default='./runs', help='Project directory for saving results')
    parser.add_argument('--save-name', default='train', help='Experiment name')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs (default: 100)')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size (default: 4)')
    parser.add_argument('--patience', type=int, default=50, help='Early stopping patience (default: 50)')
    parser.add_argument('--dropout', type=float, default=0.25, help='Dropout rate (default: 0.25)')
    args = parser.parse_args()

    run_training(args.dataset, args.save_dir, args.save_name, args.epochs,
                 args.batch_size, args.patience, args.dropout)