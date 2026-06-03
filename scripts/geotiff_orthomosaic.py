#!/usr/bin/env python3
"""Prepare orthomosaic parts and stitch refined predictions back into GeoTIFF products."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from osgeo import gdal
from PIL import Image


gdal.UseExceptions()
Image.MAX_IMAGE_PIXELS = None

PALETTE = np.array(
    [
        [0, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [0, 255, 255],
        [255, 165, 0],
        [255, 255, 0],
    ],
    dtype=np.uint8,
)


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    return np.clip(arr, 0, 255).astype(np.uint8)


def _compute_partition_count(width: int, height: int, max_part_dim: int) -> tuple[int, int]:
    if width > max_part_dim and height > max_part_dim:
        return 3, 3
    if width > max_part_dim:
        return 1, 3
    if height > max_part_dim:
        return 3, 1
    return 1, 1


def _build_parts(width: int, height: int, max_part_dim: int, stem: str):
    rows, cols = _compute_partition_count(width, height, max_part_dim)
    x_edges = np.linspace(0, width, cols + 1, dtype=int)
    y_edges = np.linspace(0, height, rows + 1, dtype=int)

    parts = []
    for row in range(rows):
        for col in range(cols):
            xoff = int(x_edges[col])
            yoff = int(y_edges[row])
            xsize = int(x_edges[col + 1] - xoff)
            ysize = int(y_edges[row + 1] - yoff)
            part_stem = f"{stem}_part_r{row}_c{col}"
            parts.append(
                {
                    "stem": part_stem,
                    "filename": f"{part_stem}.png",
                    "row": row,
                    "col": col,
                    "xoff": xoff,
                    "yoff": yoff,
                    "width": xsize,
                    "height": ysize,
                }
            )
    return rows, cols, parts


def _read_gray_window(dataset, xoff: int, yoff: int, width: int, height: int) -> np.ndarray:
    band = dataset.GetRasterBand(1)
    arr = band.ReadAsArray(xoff, yoff, width, height)
    if arr is None:
        raise RuntimeError(f"Failed to read raster window x={xoff}, y={yoff}, w={width}, h={height}")
    return _to_uint8(arr)


def _read_rgb_window(dataset, xoff: int, yoff: int, width: int, height: int) -> np.ndarray:
    if dataset.RasterCount >= 3:
        bands = []
        for band_idx in range(1, 4):
            band_arr = dataset.GetRasterBand(band_idx).ReadAsArray(xoff, yoff, width, height)
            if band_arr is None:
                raise RuntimeError(f"Failed to read band {band_idx} for raster window.")
            bands.append(_to_uint8(band_arr))
        return np.stack(bands, axis=2)

    gray = _read_gray_window(dataset, xoff, yoff, width, height)
    return np.repeat(gray[:, :, None], 3, axis=2)


def prepare_parts(args) -> None:
    input_tif = Path(args.input_tif).resolve()
    parts_dir = Path(args.parts_dir).resolve()
    metadata_path = Path(args.metadata_path).resolve()

    parts_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = gdal.Open(str(input_tif), gdal.GA_ReadOnly)
    if dataset is None:
        raise FileNotFoundError(f"Could not open GeoTIFF: {input_tif}")

    width = dataset.RasterXSize
    height = dataset.RasterYSize
    stem = input_tif.stem
    rows, cols, parts = _build_parts(width, height, args.max_part_dim, stem)

    for part in parts:
        arr = _read_gray_window(dataset, part["xoff"], part["yoff"], part["width"], part["height"])
        part["has_foreground"] = bool(np.any(arr > 0))
        Image.fromarray(arr, mode="L").save(parts_dir / part["filename"])

    metadata = {
        "source_tif": str(input_tif),
        "source_stem": stem,
        "width": width,
        "height": height,
        "rows": rows,
        "cols": cols,
        "geo_transform": list(dataset.GetGeoTransform()),
        "projection": dataset.GetProjection(),
        "parts": parts,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"Prepared {len(parts)} orthomosaic part(s) from {input_tif.name}: "
        f"grid={rows}x{cols}, size={width}x{height}"
    )


def _load_metadata(metadata_path: Path):
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _create_geotiff(path: Path, width: int, height: int, bands: int, geo_transform, projection):
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(
        str(path),
        width,
        height,
        bands,
        gdal.GDT_Byte,
        options=["COMPRESS=LZW", "TILED=YES", "BIGTIFF=IF_SAFER"],
    )
    if dataset is None:
        raise RuntimeError(f"Failed to create GeoTIFF: {path}")
    dataset.SetGeoTransform(tuple(geo_transform))
    dataset.SetProjection(projection)
    return dataset


def _write_rgb_window(dataset, rgb: np.ndarray, xoff: int, yoff: int) -> None:
    for band_idx in range(3):
        dataset.GetRasterBand(band_idx + 1).WriteArray(rgb[:, :, band_idx], xoff, yoff)


def _resolve_part_output_sizes(parts, refined_dir: Path, scale_divisor: int):
    part_sizes = {}
    for part in parts:
        if not part.get("has_foreground", True):
            part_sizes[part["stem"]] = (
                max(1, part["width"] // scale_divisor),
                max(1, part["height"] // scale_divisor),
            )
            continue

        refined_path = refined_dir / f"{part['stem']}_raw.png"
        if refined_path.exists():
            refined = np.array(Image.open(refined_path).convert("L"), dtype=np.uint8)
            part_sizes[part["stem"]] = (refined.shape[1], refined.shape[0])
        else:
            raise FileNotFoundError(f"Missing refined raw prediction for part: {refined_path}")
    return part_sizes


def stitch_outputs(args) -> None:
    input_tif = Path(args.input_tif).resolve()
    metadata_path = Path(args.metadata_path).resolve()
    refined_dir = Path(args.refined_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = _load_metadata(metadata_path)
    dataset = gdal.Open(str(input_tif), gdal.GA_ReadOnly)
    if dataset is None:
        raise FileNotFoundError(f"Could not open GeoTIFF: {input_tif}")

    width = int(metadata["width"])
    height = int(metadata["height"])
    stem = metadata["source_stem"]
    scale_divisor = max(1, int(args.scale_divisor))
    part_sizes = _resolve_part_output_sizes(metadata["parts"], refined_dir, scale_divisor)

    output_width = max(1, width // scale_divisor)
    output_height = max(1, height // scale_divisor)
    x_scale = width / float(output_width)
    y_scale = height / float(output_height)
    geo_transform = metadata["geo_transform"]
    output_geo_transform = [
        geo_transform[0],
        geo_transform[1] * x_scale,
        geo_transform[2] * y_scale,
        geo_transform[3],
        geo_transform[4] * x_scale,
        geo_transform[5] * y_scale,
    ]

    raw_ds = _create_geotiff(
        output_dir / f"{stem}_refined_raw.tif",
        output_width,
        output_height,
        1,
        output_geo_transform,
        metadata["projection"],
    )
    color_ds = _create_geotiff(
        output_dir / f"{stem}_refined_color.tif",
        output_width,
        output_height,
        3,
        output_geo_transform,
        metadata["projection"],
    )
    overlay_ds = _create_geotiff(
        output_dir / f"{stem}_refined_overlay.tif",
        output_width,
        output_height,
        3,
        output_geo_transform,
        metadata["projection"],
    )

    for part in metadata["parts"]:
        refined_path = refined_dir / f"{part['stem']}_raw.png"
        out_xoff = part["xoff"] // scale_divisor
        out_yoff = part["yoff"] // scale_divisor
        out_width, out_height = part_sizes[part["stem"]]

        if not part.get("has_foreground", True):
            refined = np.zeros((out_height, out_width), dtype=np.uint8)
        elif refined_path.exists():
            refined = np.array(Image.open(refined_path).convert("L"), dtype=np.uint8)
            if refined.shape != (out_height, out_width):
                raise ValueError(
                    f"Refined part shape mismatch for {refined_path.name}: "
                    f"expected {(out_height, out_width)}, got {refined.shape}"
                )
        else:
            raise FileNotFoundError(f"Missing refined raw prediction for part: {refined_path}")

        color = PALETTE[np.clip(refined, 0, len(PALETTE) - 1)]
        base_rgb = _read_rgb_window(dataset, part["xoff"], part["yoff"], part["width"], part["height"])
        if base_rgb.shape[:2] != (out_height, out_width):
            base_rgb = np.array(
                Image.fromarray(base_rgb).resize((out_width, out_height), resample=Image.BILINEAR),
                dtype=np.uint8,
            )
        overlay = base_rgb.copy()
        valid = refined > 0
        overlay[valid] = np.clip(
            0.55 * base_rgb[valid].astype(np.float32) + 0.45 * color[valid].astype(np.float32),
            0,
            255,
        ).astype(np.uint8)

        raw_ds.GetRasterBand(1).WriteArray(refined, out_xoff, out_yoff)
        _write_rgb_window(color_ds, color, out_xoff, out_yoff)
        _write_rgb_window(overlay_ds, overlay, out_xoff, out_yoff)

    raw_ds.FlushCache()
    color_ds.FlushCache()
    overlay_ds.FlushCache()
    raw_ds = None
    color_ds = None
    overlay_ds = None

    print(f"Stitched refined orthomosaic outputs written to {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare and stitch orthomosaic GeoTIFF parts.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Split an orthomosaic into equal parts for inference.")
    prepare.add_argument("--input-tif", required=True)
    prepare.add_argument("--parts-dir", required=True)
    prepare.add_argument("--metadata-path", required=True)
    prepare.add_argument("--max-part-dim", type=int, default=10000)

    stitch = subparsers.add_parser("stitch", help="Stitch refined part predictions back into georeferenced outputs.")
    stitch.add_argument("--input-tif", required=True)
    stitch.add_argument("--metadata-path", required=True)
    stitch.add_argument("--refined-dir", required=True)
    stitch.add_argument("--output-dir", required=True)
    stitch.add_argument("--scale-divisor", type=int, default=1)

    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "prepare":
        prepare_parts(args)
    elif args.command == "stitch":
        stitch_outputs(args)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
