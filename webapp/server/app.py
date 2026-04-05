# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Flask backend for the Railway Asset Detection web application.

Provides REST API endpoints for uploading drone orthophotography images,
running YOLOv9 inference with tiled processing (5120x5120 -> 640x640),
and exporting predictions as bounding box text files or ArcGIS shapefiles.
"""

import sys
import os
import tempfile
import shutil
from zipfile import ZipFile
from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np
import logging
import time
from waitress import serve
import geopandas as gpd
from shapely.geometry import Polygon
import threading
import re


def ensure_no_prompts():
    """Suppress interactive prompts for non-interactive server execution."""
    os.environ['DEBIAN_FRONTEND'] = 'noninteractive'
    os.environ['INTERACTIVE'] = 'false'
    os.environ['PYTHONUNBUFFERED'] = '1'


ensure_no_prompts()

base_dir = os.path.dirname(os.path.realpath(__file__))
MODELS_DIR = os.environ.get('MODELS_DIR', os.path.join(base_dir, '..', '..', 'models'))

app = Flask(__name__, static_folder='../client/build', static_url_path='')
CORS(app)
app.config['UPLOAD_FOLDER'] = 'uploads/'
app.config['MAX_CONTENT_LENGTH'] = 20000 * 1024 * 1024
app.secret_key = os.environ.get('SECRET_KEY', os.urandom(24).hex())
OUTPUT_FOLDER = os.path.join(app.config['UPLOAD_FOLDER'], 'output_files')
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def secure_filename_special_characters(filename):
    """Sanitize filename by replacing special characters with underscores."""
    return re.sub(r'[^a-zA-Z0-9_.\-+]', '_', filename)


def process_image_and_save_txt(image_path, model, name_file):
    """Run tiled YOLOv9 inference on a large image and save normalized bounding boxes.

    Resizes the input image to 5120x5120, splits into 640x640 tiles,
    runs inference on each tile, and writes normalized bounding box
    coordinates to a text file.
    """
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    large_image = Image.open(image_path)
    img_width, img_height = 5120, 5120
    seg_width, seg_height = 640, 640
    resized_image = large_image.resize((img_width, img_height))
    scale_x = large_image.width / img_width
    scale_y = large_image.height / img_height
    all_bboxes = []

    for i in range(0, img_height, seg_height):
        for j in range(0, img_width, seg_width):
            segment = resized_image.crop((j, i, j + seg_width, i + seg_height))
            segment_cv = cv2.cvtColor(np.array(segment), cv2.COLOR_RGB2BGR)
            pred = model(segment_cv, imgsz=seg_width)
            boxes = pred[0].boxes.xyxy.tolist()
            classes = pred[0].boxes.cls.tolist()
            conf = pred[0].boxes.conf.tolist()
            names = pred[0].names
            for (x1, y1, x2, y2), cls, conf_level in zip(boxes, classes, conf):
                if conf_level >= 0.0:
                    x1_norm = (x1 * scale_x + j * scale_x) / large_image.width
                    y1_norm = (y1 * scale_y + i * scale_y) / large_image.height
                    x2_norm = (x2 * scale_x + j * scale_x) / large_image.width
                    y2_norm = (y2 * scale_y + i * scale_y) / large_image.height
                    all_bboxes.append((names[cls], x1_norm, y1_norm, x2_norm, y2_norm, conf_level))

    output_filename = secure_filename_special_characters(
        os.path.basename(name_file).replace('.tif', '.txt').replace('.jpg', '.txt')
    )
    output_filepath = os.path.join(OUTPUT_FOLDER, output_filename)

    with open(output_filepath, 'w') as f:
        for cls, x1, y1, x2, y2, conf_level in all_bboxes:
            f.write(f"{cls} {x1} {y1} {x2} {y2} {conf_level}\n")

    return output_filepath


def get_transformation_params(georef_path):
    """Read affine transformation parameters from a TFW/JGW world file."""
    with open(georef_path, 'r') as f:
        params = [float(line.strip()) for line in f.readlines()]
    return params


def bbox_to_polygon(cx, cy, w, h, params):
    """Convert a bounding box to a geographic polygon using affine parameters."""
    a, d, b, e, c, f = params
    half_width = w / 2.0
    half_height = h / 2.0
    geo_cx = a * cx + b * cy + c
    geo_cy = d * cx + e * cy + f
    geo_half_width = a * half_width
    geo_half_height = e * half_height
    return Polygon([
        (geo_cx - geo_half_width, geo_cy + geo_half_height),
        (geo_cx + geo_half_width, geo_cy + geo_half_height),
        (geo_cx + geo_half_width, geo_cy - geo_half_height),
        (geo_cx - geo_half_width, geo_cy - geo_half_height)
    ])


def create_shapefiles_from_bboxes(image_directory, bbox_directory):
    """Generate ArcGIS-compatible shapefiles from bounding box predictions.

    Reads georeferencing files (TFW/JGW) to transform pixel coordinates
    into EPSG:3763 (ETRS89 / Portugal TM06) geographic coordinates.
    """
    shapefile_paths = []
    for image_filename in os.listdir(image_directory):
        if image_filename.endswith((".tif", ".jpg")):
            base_name = os.path.splitext(image_filename)[0]
            bbox_file_path = os.path.join(bbox_directory, base_name + ".txt")
            georef_file_path = os.path.join(
                image_directory,
                base_name + (".tfw" if image_filename.endswith(".tif") else ".jgw")
            )
            prj_file_path = os.path.join(
                image_directory,
                base_name + (".prj" if image_filename.endswith(".tif") else ".jpg.xml")
            )

            if os.path.exists(bbox_file_path) and os.path.exists(georef_file_path) and os.path.exists(prj_file_path):
                params = get_transformation_params(georef_file_path)
                bbox_data = []
                large_image = Image.open(os.path.join(image_directory, image_filename))
                for line in open(bbox_file_path, 'r'):
                    parts = line.strip().split()
                    if len(parts) == 6:
                        label, x1, y1, x2, y2, conf = parts
                        x1, y1, x2, y2 = map(float, [x1, y1, x2, y2])
                        x1, y1, x2, y2 = (
                            x1 * large_image.width, y1 * large_image.height,
                            x2 * large_image.width, y2 * large_image.height
                        )
                        w, h = x2 - x1, y2 - y1
                        cx, cy = x1 + w / 2, y1 + h / 2
                        polygon = bbox_to_polygon(cx, cy, w, h, params)
                        bbox_data.append({'geometry': polygon, 'Label': label, 'Confidence': conf})
                    else:
                        logging.debug(f"Invalid bbox format in file {bbox_file_path}")
                if bbox_data:
                    output_shapefile = os.path.join(image_directory, f"{base_name}_BoundingBoxes_{label}.shp")
                    gdf = gpd.GeoDataFrame(bbox_data, crs="EPSG:3763")
                    gdf.set_geometry('geometry', inplace=True)
                    gdf.to_file(output_shapefile)
                    shapefile_paths.append(output_shapefile)
                else:
                    logging.debug(f"No valid bbox data found in file {bbox_file_path}")
    return shapefile_paths


@app.route('/api/upload', methods=['POST'])
def upload_files():
    """Handle image uploads, run YOLOv9 inference, and return predictions as a ZIP."""
    model_selection = request.form['model']
    model_path = os.path.join(MODELS_DIR, model_selection)
    model = YOLO(model_path)
    zip_dir = tempfile.mkdtemp()
    zip_path = os.path.join(zip_dir, 'output_files.zip')
    files = request.files.getlist('files')

    if not files:
        logging.debug('No files uploaded.')
        return jsonify({'error': 'No files or directories were uploaded.'}), 400

    all_files = []
    for file in files:
        if file:
            filename = secure_filename_special_characters(os.path.basename(file.filename))
            base_filename = os.path.basename(filename)
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], base_filename)
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            file.save(save_path)
            logging.debug(f'File saved: {save_path}')
            all_files.append(save_path)

    with ZipFile(zip_path, 'w') as zipf:
        for file_path in all_files:
            if file_path.endswith(('.tif', '.jpg')):
                filename = secure_filename_special_characters(os.path.basename(file_path))
                txt_file_path = process_image_and_save_txt(file_path, model, filename)
                zipf.write(txt_file_path, arcname=os.path.basename(txt_file_path))
                logging.debug(f"TXT file added to zip: {txt_file_path}")

    logging.debug(f'Zip file created at: {zip_path}')
    return jsonify({'zip_path': zip_path, 'all_files': all_files})


@app.route('/api/combine_zips', methods=['POST'])
def combine_zips():
    """Combine multiple prediction ZIPs and optionally generate shapefiles."""
    zip_paths = request.json.get('zip_paths', [])
    all_files = request.json.get('all_files', [])
    combined_zip_dir = tempfile.mkdtemp()
    combined_zip_path = os.path.join(combined_zip_dir, 'combined_output_files.zip')

    create_shapefiles = (
        any(file.endswith(('.tfw', '.jgw')) for file in all_files)
        and any(file.endswith(('.prj', '.xml')) for file in all_files)
    )

    try:
        with ZipFile(combined_zip_path, 'w') as combined_zip:
            for zip_path in zip_paths:
                with ZipFile(zip_path, 'r') as zipf:
                    for file_info in zipf.infolist():
                        if create_shapefiles and file_info.filename.endswith('.txt'):
                            logging.debug(f"Skipping .txt file: {file_info.filename}")
                            continue
                        with zipf.open(file_info.filename) as source_file:
                            combined_zip.writestr(file_info, source_file.read())

            if create_shapefiles:
                shapefile_paths = create_shapefiles_from_bboxes(app.config['UPLOAD_FOLDER'], OUTPUT_FOLDER)
                for shapefile in shapefile_paths:
                    for ext in ['.shp', '.shx', '.dbf', '.prj', '.xml']:
                        shapefile_path = shapefile.replace('.shp', ext)
                        if os.path.exists(shapefile_path):
                            combined_zip.write(shapefile_path, arcname=os.path.basename(shapefile_path))
                            logging.debug(f"Shapefile added to zip: {shapefile_path}")

        file_handle = open(combined_zip_path, 'rb')
        response = send_file(file_handle, as_attachment=True, download_name='combined_output_files.zip')
        response.headers["Content-Disposition"] = "attachment; filename=combined_output_files.zip"
        cleanup_thread = threading.Thread(target=cleanup, args=(zip_paths, combined_zip_dir, file_handle))
        cleanup_thread.start()
        return response
    except Exception as e:
        logging.error(f"Error during processing: {e}")
        return jsonify({'error': str(e)}), 500


def cleanup(zip_paths, combined_zip_dir, file_handle):
    """Remove temporary files and directories after the response is sent."""
    logging.debug('Cleanup started.')
    try:
        time.sleep(5)
        file_handle.close()
        for zip_path in zip_paths:
            dir_path = os.path.dirname(zip_path)
            if os.path.exists(dir_path):
                shutil.rmtree(dir_path)
                logging.debug(f'Removed directory: {dir_path}')
        if os.path.exists(combined_zip_dir):
            shutil.rmtree(combined_zip_dir)
            logging.debug(f'Removed combined zip directory: {combined_zip_dir}')
        if os.path.exists(app.config["UPLOAD_FOLDER"]):
            shutil.rmtree(app.config["UPLOAD_FOLDER"])
            logging.debug(f'Removed upload folder: {app.config["UPLOAD_FOLDER"]}')
    except PermissionError as e:
        logging.error(f"PermissionError during cleanup: {e}")
        time.sleep(5)
        try:
            for zip_path in zip_paths:
                dir_path = os.path.dirname(zip_path)
                if os.path.exists(dir_path):
                    shutil.rmtree(dir_path)
            if os.path.exists(combined_zip_dir):
                shutil.rmtree(combined_zip_dir)
            if os.path.exists(app.config["UPLOAD_FOLDER"]):
                shutil.rmtree(app.config["UPLOAD_FOLDER"])
        except Exception as e:
            logging.error(f"Failed to clean up on second attempt: {str(e)}", exc_info=True)
    except Exception as e:
        logging.error(f"Error during cleanup: {e}")


@app.route('/', methods=['GET'])
def serve_react_app():
    """Serve the React frontend."""
    return app.send_static_file('index.html')


if __name__ == '__main__':
    print('\nRunning on http://localhost:8000')
    serve(app, host='0.0.0.0', port=8000, connection_limit=3000, channel_timeout=5000)