# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Run inference on a single image and visualize detection results.

Loads a trained YOLOv9 model and runs prediction on a specified image,
drawing bounding boxes with class labels and confidence scores.
"""

import argparse
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt


def run_inference(model_path, image_path, imgsz, conf_threshold):
    """Run YOLOv9 inference and display annotated results."""
    model = YOLO(model_path)
    pred = model(image_path, imgsz=imgsz)
    boxes = pred[0].boxes.xyxy.tolist()
    classes = pred[0].boxes.cls.tolist()
    conf = pred[0].boxes.conf.tolist()
    names = pred[0].names

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    for (x1, y1, x2, y2), cls, conf_level in zip(boxes, classes, conf):
        if conf_level >= conf_threshold:
            image = cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
            label = f"{names[cls]} {conf_level:.2f}"
            image = cv2.putText(image, label, (int(x1), int(y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    plt.figure(figsize=(12, 8))
    plt.imshow(image)
    plt.axis('off')
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run YOLOv9 inference on a single image')
    parser.add_argument('--model', required=True, help='Path to trained model weights (.pt)')
    parser.add_argument('--image', required=True, help='Path to input image')
    parser.add_argument('--imgsz', type=int, default=5000, help='Inference image size (default: 5000)')
    parser.add_argument('--conf', type=float, default=0.0, help='Confidence threshold (default: 0.0)')
    args = parser.parse_args()

    run_inference(args.model, args.image, args.imgsz, args.conf)