# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""LAR-YOLOv8: Custom architecture with CloAttention and TransformerEncoder.

Experimental comparison architecture used alongside the primary YOLOv9c model.
Implements custom attention modules (BiAtt, CloAtt) and a TransformerEncoder
for enhanced feature extraction, plus Rotational IoU (RIOU) loss for
oriented bounding box regression.

The YAML architecture configuration is stored separately in
pipeline/configs/lar_yolov8.yaml.
"""

import torch
import torch.nn as nn
import cv2
import numpy as np
from shapely.geometry import Polygon


class TransformerEncoder(nn.Module):
    """Self-attention module inserted after SPPF for global context aggregation."""

    def __init__(self, embed_dim, num_heads):
        super(TransformerEncoder, self).__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            activation='relu'
        )
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=1)

    def forward(self, x):
        x = x.permute(2, 0, 1)  # [batch, features, seq] -> [seq, batch, features]
        x = self.transformer_encoder(x)
        x = x.permute(1, 2, 0)  # Revert to original shape
        return x


class BiAtt(nn.Module):
    """Bi-directional attention module with residual connection.

    Computes query-key-value self-attention over spatial feature maps,
    using 1x1 convolutions for projection.
    """

    def __init__(self, channels):
        super(BiAtt, self).__init__()
        self.query = nn.Conv2d(channels, channels // 8, 1)
        self.key = nn.Conv2d(channels, channels // 8, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch_size, _, height, width = x.size()
        q = self.query(x).view(batch_size, -1, height * width)
        k = self.key(x).view(batch_size, -1, height * width)
        v = self.value(x).view(batch_size, -1, height * width)

        energy = torch.bmm(q.permute(0, 2, 1), k)
        attention = self.softmax(energy)
        out = torch.bmm(v, attention.permute(0, 2, 1))
        out = out.view(batch_size, -1, height, width)

        return out + x  # Residual connection


class CloAtt(nn.Module):
    """Iterative bi-directional attention with residual connections.

    Applies BiAtt attention iteratively, accumulating residual connections
    over multiple iterations for deeper feature refinement.
    """

    def __init__(self, channels, iterations=3):
        super(CloAtt, self).__init__()
        self.iterations = iterations
        self.attention = BiAtt(channels)

    def forward(self, x):
        residual = x
        for _ in range(self.iterations):
            x = self.attention(x) + residual
        return x


def rotate_box(corners, angle, cx, cy, k):
    """Rotate bounding box corners around a center point."""
    corners = np.hstack((corners, np.ones((corners.shape[0], 1))))
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    calculated = np.dot(M, corners.T).T
    return calculated[:, :2]


def convert_format(bbox):
    """Convert a rotated bounding box from center format to corner coordinates."""
    cx, cy, w, h, angle = bbox
    dx = w / 2
    dy = h / 2
    corners = np.array([
        [cx - dx, cy - dy],
        [cx + dx, cy - dy],
        [cx + dx, cy + dy],
        [cx - dx, cy + dy]
    ])
    corners = rotate_box(corners, angle, cx, cy, 1)
    return corners


def calculate_iou(box1, box2):
    """Calculate intersection over union for two rotated bounding boxes."""
    poly1 = Polygon(convert_format(box1))
    poly2 = Polygon(convert_format(box2))

    if not poly1.is_valid or not poly2.is_valid:
        return 0.0

    inter_area = poly1.intersection(poly2).area
    union_area = poly1.union(poly2).area

    if union_area == 0:
        return 0.0

    return inter_area / union_area


def riou(boxes1, boxes2):
    """Calculate Rotational IoU (RIOU) for batches of oriented bounding boxes.

    RIOU extends standard IoU to handle rotated bounding boxes by converting
    each box to a polygon and computing geometric intersection/union areas.
    Useful for aerial imagery where objects appear at arbitrary orientations.
    """
    assert boxes1.size(0) == boxes2.size(0), "Input boxes must have the same batch size"
    batch_size = boxes1.size(0)
    ious = torch.zeros(batch_size, dtype=torch.float32)
    for i in range(batch_size):
        ious[i] = calculate_iou(boxes1[i].numpy(), boxes2[i].numpy())
    return ious