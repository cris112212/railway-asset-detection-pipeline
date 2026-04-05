# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Export bounding box predictions to ArcGIS-compatible shapefiles.

Converts pixel-space bounding box coordinates to geographic coordinates
using affine transformation parameters from TFW/JGW world files, then
creates ESRI Shapefiles with EPSG:3763 (ETRS89 / Portugal TM06) projection.

Note: This script requires the arcpy module, which is part of ArcGIS Pro.
For a standalone alternative, see the webapp's server/app.py which uses
GeoPandas and Shapely for the same transformation.
"""

import argparse
import os

try:
    import arcpy
except ImportError:
    print("Warning: arcpy module not found. This script requires ArcGIS Pro.")
    print("For a standalone alternative, use the GeoPandas-based export in webapp/server/app.py")
    exit(1)


def get_transformation_params(tfw_path):
    """Read affine transformation parameters from a TFW/JGW world file."""
    with open(tfw_path, 'r') as f:
        params = [float(line.strip()) for line in f.readlines()]
    return params


def bbox_to_polygon(cx, cy, w, h, params):
    """Convert a bounding box to an ArcGIS polygon using affine parameters."""
    a, d, b, e, c, f = params
    half_width = w / 2.0
    half_height = h / 2.0
    geo_cx = a * cx + b * cy + c
    geo_cy = d * cx + e * cy + f
    geo_half_width = a * half_width
    geo_half_height = e * half_height
    return [
        arcpy.Point(geo_cx - geo_half_width, geo_cy + geo_half_height),
        arcpy.Point(geo_cx + geo_half_width, geo_cy + geo_half_height),
        arcpy.Point(geo_cx + geo_half_width, geo_cy - geo_half_height),
        arcpy.Point(geo_cx - geo_half_width, geo_cy - geo_half_height),
    ]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export detections to ArcGIS shapefiles')
    parser.add_argument('--image-dir', required=True, help='Directory with images and georef files (.tfw, .prj)')
    parser.add_argument('--bbox-dir', required=True, help='Directory with prediction text files')
    args = parser.parse_args()

    for image_filename in os.listdir(args.image_dir):
        if image_filename.endswith(".tif"):
            base_name = os.path.splitext(image_filename)[0]
            output_shapefile = os.path.join(args.image_dir, f"{base_name}_BoundingBoxes.shp")
            bbox_file_path = os.path.join(args.bbox_dir, base_name + ".txt")
            tfw_file_path = os.path.join(args.image_dir, base_name + ".tfw")
            prj_file_path = os.path.join(args.image_dir, base_name + ".prj")

            if os.path.exists(bbox_file_path) and os.path.exists(tfw_file_path) and os.path.exists(prj_file_path):
                spatial_ref = arcpy.SpatialReference(prj_file_path)
                params = get_transformation_params(tfw_file_path)
                arcpy.CreateFeatureclass_management(
                    out_path=os.path.dirname(output_shapefile),
                    out_name=os.path.basename(output_shapefile),
                    geometry_type="POLYGON",
                    spatial_reference=spatial_ref
                )
                arcpy.AddField_management(output_shapefile, "Label", "TEXT")
                with open(bbox_file_path, 'r') as bbox_file:
                    with arcpy.da.InsertCursor(output_shapefile, ['SHAPE@', 'Label']) as cursor:
                        for line in bbox_file:
                            parts = line.strip().split()
                            if len(parts) == 5:
                                label, cx, cy, w, h = parts
                                cx, cy, w, h = map(float, [cx, cy, w, h])
                                polygon = arcpy.Polygon(
                                    arcpy.Array(bbox_to_polygon(cx, cy, w, h, params)),
                                    spatial_ref
                                )
                                cursor.insertRow([polygon, label])
                            else:
                                print(f"Invalid bbox format in file {bbox_file_path}")

    print("Finished creating bounding box shapefiles for each image.")