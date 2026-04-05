# Railway Asset Detection Pipeline

End-to-end system for detecting railway infrastructure assets from aerial drone orthophotography, using YOLOv9 with a custom data pipeline and a Flask + React web application for batch inference and ArcGIS shapefile export. Built during an internship at Infraestruturas de Portugal (IP).

---

## Features

- **YOLOv9c** as the primary detection model, with a custom **LAR-YOLOv8** (CloAttention + TransformerEncoder) as comparison architecture
- **6 asset classes**: Travessa Bibloco, Baliza de Convel, Travessa de Madeira, Travessa de Betão, AMV, LR
- **Tiled inference pipeline** — resizes large orthophotos (5000×5000 px) to 5120×5120, splits into 640×640 tiles, and aggregates predictions with coordinate denormalization
- **Data augmentation** — image rotation with bounding box coordinate transform, random noise injection, gravel texture overlay
- **Web application** (Flask + React) — upload drone images, select a trained model, download predictions as ZIP
- **ArcGIS shapefile export** — transforms pixel-space bounding boxes to EPSG:3763 (ETRS89 / Portugal TM06) geographic coordinates

---

## Architecture

```
railway-asset-detection-pipeline/
├── webapp/
│   ├── server/
│   │   └── app.py                    ← Flask backend: upload, tiled inference, shapefile export
│   └── client/
│       ├── package.json
│       ├── public/                   ← React public assets
│       └── src/
│           ├── App.js                ← React entry point
│           └── components/
│               ├── FileUpload.jsx    ← Upload UI with model selection and progress bar
│               └── FileUpload.css
│
├── pipeline/
│   ├── augmentation/
│   │   ├── add_random_noise.py       ← Gaussian noise outside bounding box regions
│   │   ├── apply_gravel_texture.py   ← Gravel texture overlay from sampled images
│   │   ├── rotate_images.py          ← N-degree rotation with bbox coordinate transform
│   │   └── gravel/                   ← Texture sample images
│   ├── preprocessing/
│   │   ├── tile_images.py            ← Split large images into 640×640 tiles
│   │   ├── train_test_split.py       ← Stratified train/val dataset split
│   │   └── verify_image_label_pairs.py ← Remove orphaned label files
│   └── configs/
│       ├── dataset.yaml              ← YOLOv9 dataset configuration
│       └── lar_yolov8.yaml           ← LAR-YOLOv8 architecture definition
│
├── training/
│   ├── train.py                      ← YOLOv9 training with Ultralytics
│   ├── test.py                       ← Single-image inference and visualization
│   ├── lar_yolov8.py                 ← TransformerEncoder, BiAtt, CloAtt, RIOU modules
│   └── evaluate.py                   ← Precision, recall, F1, ROC, confusion matrix
│
├── inference/
│   ├── batch_detect.py               ← Batch tiled inference on large orthophotos
│   ├── plot_detections.py            ← Visualize predictions overlaid on images
│   └── export_to_arcgis.py           ← Convert predictions to ArcGIS shapefiles
│
├── models/                           ← Trained model weights (.pt, gitignored)
├── requirements.txt
└── .gitignore
```

---

## Key Algorithms

### Image Tiling Strategy

Large drone orthophotos cannot be processed directly by YOLO at full resolution. The pipeline:

1. Resizes each image to 5120×5120 pixels
2. Splits into an 8×8 grid of 640×640 tiles
3. Runs inference independently on each tile
4. Scales bounding box coordinates back to the original image dimensions
5. Normalizes coordinates relative to the full image for output

### LAR-YOLOv8 (Comparison Architecture)

| Component | Description |
|---|---|
| Backbone | YOLOv8 with `C2f-CloAtt` blocks at P3/P4 for local attention |
| TransformerEncoder | Self-attention layer after SPPF for global context aggregation |
| CloAtt | Iterative bi-directional attention with residual connections |
| RIOU Loss | Rotational IoU for oriented bounding box regression |

### Data Augmentation Pipeline

| Method | Script | Description |
|---|---|---|
| Rotation | `rotate_images.py` | N-degree step rotation (0–360°) with affine bbox transform |
| Random Noise | `add_random_noise.py` | Gaussian noise applied outside bounding box regions |
| Gravel Texture | `apply_gravel_texture.py` | Background replacement with sampled gravel pixel colors |

### Geospatial Export

Bounding box predictions are transformed to geographic coordinates using TFW/JGW affine parameters:

$$\begin{bmatrix} X_{geo} \\ Y_{geo} \end{bmatrix} = \begin{bmatrix} a & b \\ d & e \end{bmatrix} \begin{bmatrix} x_{px} \\ y_{px} \end{bmatrix} + \begin{bmatrix} c \\ f \end{bmatrix}$$

Output shapefiles use **EPSG:3763** (ETRS89 / Portugal TM06) coordinate reference system.

---

## Getting Started

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended for training and inference)
- Node.js 18+ (for frontend development only)

### Installation

```bash
# Clone the repository
git clone https://github.com/cris112212/railway-asset-detection-pipeline.git
cd railway-asset-detection-pipeline

# Install Python dependencies
pip install -r requirements.txt

# (Optional) Install frontend dependencies
cd webapp/client
npm install
npm run build
cd ../..
```

### Model Weights

Trained model weights (`.pt` files) are not included in this repository due to their size (~50 MB each). To use the web application or inference scripts, either:

- **Train your own models** using `training/train.py` with your dataset
- **Contact the author** for pre-trained weights

Place model files in the `models/` directory.

### Running the Web Application

```bash
# Start the Flask server (serves React frontend + API)
cd webapp/server
python app.py
# Open http://localhost:8000
```

### Running Pipeline Scripts

All scripts accept `--help` for detailed argument descriptions:

```bash
# Tile large images into 640x640 segments
python pipeline/preprocessing/tile_images.py \
    --input-dir ./data/raw \
    --output-dir ./data/tiles \
    --tile-size 640

# Augment with rotation
python pipeline/augmentation/rotate_images.py \
    --image-dir ./data/tiles/images/train \
    --bbox-dir ./data/tiles/labels/train \
    --output-image-dir ./data/augmented/images/train \
    --output-bbox-dir ./data/augmented/labels/train \
    --angle 10

# Train YOLOv9
python training/train.py \
    --dataset pipeline/configs/dataset.yaml \
    --save-dir ./runs \
    --epochs 100

# Batch inference on orthophotos
python inference/batch_detect.py \
    --input-dir ./data/orthophotos \
    --output-dir ./results \
    --model models/Bibloco.pt
```

---

## Tech Stack

- **Detection** — YOLOv9 (Ultralytics), PyTorch, CUDA
- **Image Processing** — OpenCV, Pillow
- **Backend** — Flask, Waitress (WSGI server), Flask-CORS
- **Frontend** — React, Axios
- **Geospatial** — GeoPandas, Shapely, EPSG:3763 (ETRS89 / Portugal TM06)
- **Evaluation** — scikit-learn (precision-recall, ROC, F1), Matplotlib

---

## Background

Developed during an internship at **Infraestruturas de Portugal (IP)** for automated detection and geospatial mapping of railway infrastructure assets from drone orthophotography. Part of the Master's thesis at **Instituto Superior de Engenharia de Lisboa (ISEL)**.

The detection model and evaluation methodology are described in the companion repository [`railway-asset-detection`](https://github.com/cris112212/railway-asset-detection), which focuses on the research paper and model architecture comparison.