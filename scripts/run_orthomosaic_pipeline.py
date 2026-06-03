#!/usr/bin/env python3
"""Run the substrate+bank+SNIC pipeline on orthomosaic parts and stitch the refined outputs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SUPPORTED_TIF_EXTENSIONS = {".tif", ".tiff"}
DEFAULT_BANK_CHECKPOINT = "Trained_weight/deeplabv3_resnet50_substrate_weight_bal_deeplab_accuracy_1024x1024_bankonly.pth"
DEFAULT_GEOTIFF_PYTHON = [
    Path(r"C:\Program Files\QGIS 3.44.6\apps\Python312\python.exe"),
    Path(r"C:\Program Files\QGIS 3.44.6\bin\python.exe"),
]


def _resolve_backbone(model: str, backbone: str | None) -> str:
    if backbone:
        return backbone
    defaults = {
        "fcn8s": "vgg16",
        "fcn32s": "vgg16",
        "deeplabv3": "resnet50",
        "psp": "resnet50",
        "denseaspp": "densenet121",
    }
    return defaults[model]


def _find_first_tif(directory: Path) -> Path:
    candidates = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_TIF_EXTENSIONS
    )
    if not candidates:
        raise FileNotFoundError(f"No .tif/.tiff files found in {directory}")
    return candidates[0]


def _find_geotiff_python(explicit_path: str | None) -> str:
    if explicit_path:
        path = Path(explicit_path)
        if not path.exists():
            raise FileNotFoundError(f"GeoTIFF helper interpreter not found: {path}")
        return str(path)

    try:
        import osgeo  # type: ignore  # noqa: F401

        return sys.executable
    except Exception:
        pass

    env_path = os.environ.get("SEGSP_GEOTIFF_PYTHON")
    if env_path and Path(env_path).exists():
        return env_path

    for candidate in DEFAULT_GEOTIFF_PYTHON:
        if candidate.exists():
            return str(candidate)

    qgis_apps = Path(r"C:\Program Files").glob(r"QGIS *\apps\Python*\python.exe")
    for candidate in qgis_apps:
        if candidate.exists():
            return str(candidate)

    qgis_bin = Path(r"C:\Program Files").glob(r"QGIS *\bin\python.exe")
    for candidate in qgis_bin:
        if candidate.exists():
            return str(candidate)

    raise FileNotFoundError(
        "Could not find a Python interpreter with GDAL/osgeo support. "
        "Pass --geotiff-python-exe or set SEGSP_GEOTIFF_PYTHON."
    )


def _run(cmd: list[str], cwd: Path) -> None:
    printable = " ".join(f'"{part}"' if " " in part else part for part in cmd)
    print(f"Running: {printable}")
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _build_valid_parts_dir(parts_dir: Path, metadata_path: Path) -> Path:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    valid_dir = parts_dir.parent / "parts_valid"
    valid_dir.mkdir(parents=True, exist_ok=True)

    for part in metadata["parts"]:
        if not part.get("has_foreground", True):
            continue
        src = parts_dir / part["filename"]
        dst = valid_dir / part["filename"]
        if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
            shutil.copy2(src, dst)

    return valid_dir


def parse_args():
    parser = argparse.ArgumentParser(description="Run the orthomosaic part-based prediction pipeline.")
    parser.add_argument("--model", required=True, choices=["fcn8s", "fcn32s", "deeplabv3", "psp", "denseaspp"])
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--orthomosaic-path", default=None, help="Single orthomosaic .tif path. Defaults to the first file in --orthomosaic-dir.")
    parser.add_argument("--orthomosaic-dir", default="tif-files", help="Directory searched when --orthomosaic-path is not provided.")
    parser.add_argument("--max-part-dim", type=int, default=10000, help="If width/height exceed this value, split into 3 or 9 equal parts.")
    parser.add_argument("--bank-checkpoint", default=DEFAULT_BANK_CHECKPOINT)
    parser.add_argument("--bank-class-index", type=int, default=1)
    parser.add_argument("--bank-output-index", type=int, default=5)
    parser.add_argument("--output-tag", default="whole_mosaic_q4_bank_after_refine", help="Suffix appended to the stitched output folder name.")
    parser.add_argument("--no-cuda", action="store_true", default=False)
    parser.add_argument("--inference-python-exe", default=None, help="Interpreter used for model inference. Defaults to the current Python.")
    parser.add_argument("--geotiff-python-exe", default=None, help="Interpreter used for GeoTIFF prep/stitch. Defaults to a QGIS Python if needed.")
    return parser.parse_args()


def main():
    args = parse_args()
    backbone = _resolve_backbone(args.model, args.backbone)

    orthomosaic_path = (
        Path(args.orthomosaic_path).resolve()
        if args.orthomosaic_path
        else _find_first_tif((REPO_ROOT / args.orthomosaic_dir).resolve())
    )
    if not orthomosaic_path.exists():
        raise FileNotFoundError(f"Orthomosaic not found: {orthomosaic_path}")

    inference_python = args.inference_python_exe or sys.executable
    geotiff_python = _find_geotiff_python(args.geotiff_python_exe)

    source_stem = orthomosaic_path.stem
    exp_name = f"{args.model}_{backbone}_substrate_predonly"
    work_dir = REPO_ROOT / "orthomosaic_work" / source_stem
    parts_dir = work_dir / "parts"
    metadata_path = work_dir / "parts_metadata.json"
    stitched_folder_name = source_stem if not args.output_tag else f"{source_stem}_{args.output_tag}"
    stitched_dir = REPO_ROOT / "orthomosaic_outputs" / exp_name / stitched_folder_name
    refined_dir = REPO_ROOT / "superpixel_refinement" / exp_name

    parts_dir.mkdir(parents=True, exist_ok=True)
    stitched_dir.mkdir(parents=True, exist_ok=True)

    prepare_cmd = [
        geotiff_python,
        str(SCRIPT_DIR / "geotiff_orthomosaic.py"),
        "prepare",
        "--input-tif",
        str(orthomosaic_path),
        "--parts-dir",
        str(parts_dir),
        "--metadata-path",
        str(metadata_path),
        "--max-part-dim",
        str(args.max_part_dim),
    ]
    _run(prepare_cmd, REPO_ROOT)

    valid_parts_dir = _build_valid_parts_dir(parts_dir, metadata_path)
    valid_parts = sorted(valid_parts_dir.glob("*.png"))

    if valid_parts:
        inference_cmd = [
            inference_python,
            str(SCRIPT_DIR / "run_inference.py"),
            "--model",
            args.model,
            "--backbone",
            backbone,
            "--dataset",
            "substrate",
            "--checkpoint",
            str((REPO_ROOT / args.checkpoint).resolve() if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)),
            "--images-dir",
            str(valid_parts_dir),
            "--pred-only",
            "--bank-checkpoint",
            str((REPO_ROOT / args.bank_checkpoint).resolve() if not Path(args.bank_checkpoint).is_absolute() else Path(args.bank_checkpoint)),
            "--bank-class-index",
            str(args.bank_class_index),
            "--bank-output-index",
            str(args.bank_output_index),
            "--snic-downscale",
            "4",
            "--large-input-scale-divisor",
            "1",
        ]
        if args.no_cuda:
            inference_cmd.append("--no-cuda")
        _run(inference_cmd, REPO_ROOT)
    else:
        print("No valid foreground parts were found. Skipping model prediction and stitching empty outputs.")

    stitch_cmd = [
        geotiff_python,
        str(SCRIPT_DIR / "geotiff_orthomosaic.py"),
        "stitch",
        "--input-tif",
        str(orthomosaic_path),
        "--metadata-path",
        str(metadata_path),
        "--refined-dir",
        str(refined_dir),
        "--output-dir",
        str(stitched_dir),
        "--scale-divisor",
        "4",
    ]
    _run(stitch_cmd, REPO_ROOT)

    print(f"Orthomosaic pipeline complete for {orthomosaic_path.name}")
    print(f"Parts directory: {parts_dir}")
    print(f"Refined stitched outputs: {stitched_dir}")


if __name__ == "__main__":
    main()
