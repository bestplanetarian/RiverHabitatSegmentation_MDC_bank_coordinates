#!/usr/bin/env python3
"""
SNICdemo.py

Purpose
-------
Run SNIC superpixel segmentation on each test image, then refine a raw semantic
segmentation prediction using superpixel majority voting (mode within each
superpixel). Saves a color visualization of the refined predictions and prints
aggregate metrics (confusion matrix, per-class P/R/F1/F2, overall accuracy).

Assumptions / repository layout
-------------------------------
This script assumes it lives inside a repository where:
- runs/<exp_name> contains raw predictions named: <image_stem>_raw.png
- the input image folder contains grayscale test images in supported raster formats
- test_images/label_removed_labels contains grayscale label masks (0=background)
- superpixel_refinement/<exp_name> will be created for outputs

Environment
-----------
SEgSP_MODEL: one of {fcn8s, fcn32s, deeplabv3, psp, denseaspp}
"""

from __future__ import annotations

import os
from pathlib import Path
from timeit import default_timer as timer

import cv2
import numpy as np
from PIL import Image
from cffi import FFI
from sklearn.metrics import confusion_matrix

from _snic.lib import SNIC_main
import doing_majority_voting

# Environment flag: if true, run superpixel refinement + save only (skip evaluation metrics)
PRED_ONLY = os.getenv("PRED_ONLY", "").strip().lower() in {"1", "true", "yes", "y"}


# -----------------------------
# Configuration (defaults)
# -----------------------------
Image.MAX_IMAGE_PIXELS = None  # allow very large images

DEFAULT_NUM_SUPERPIXELS = 3000
DEFAULT_COMPACTNESS = 1.0
DEFAULT_DO_RGB_TO_LAB = False  # SNIC supports Lab if the image is 3-channel
DEFAULT_SNIC_DOWNSCALE = 4
DEFAULT_REFINEMENT_TILE_SIZE = 0
UPSAMPLE_REFINED_TO_INPUT = os.getenv("SEgSP_UPSAMPLE_REFINED_TO_INPUT", "").strip().lower() in {"1", "true", "yes", "y"}

# Class IDs used in your pipeline (background = 0)
LABELS_TO_INCLUDE = [1, 2, 3, 4, 5]
CLASS_NAMES = {
    1: "Shadow",
    2: "Fine",
    3: "Boulder",
    4: "Rocky Fine",
    5: "Bank",
}
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# -----------------------------
# Utility functions
# -----------------------------
def _segment_snic_pil(
    img: Image.Image,
    num_superpixels: int = DEFAULT_NUM_SUPERPIXELS,
    compactness: float = DEFAULT_COMPACTNESS,
    do_rgb_to_lab: bool = DEFAULT_DO_RGB_TO_LAB,
    downscale: int = 4,
) -> tuple[np.ndarray, int]:
    """
    Run SNIC to generate a superpixel label map.

    Notes
    -----
    Your original code:
    - Loads image in grayscale ("L")
    - Downscales by 4x for speed
    - Replicates to 3 channels before SNIC (Image.merge("RGB", ...))

    Returns
    -------
    labels : (H, W) int32 array
        Superpixel id per pixel.
    numlabels : int
        Number of superpixel labels returned by SNIC.
    """
    img = img.convert("L")

    if downscale and downscale > 1:
        new_size = (img.width // downscale, img.height // downscale)
        img = img.resize(new_size, resample=Image.BILINEAR)

    # Replicate grayscale to 3 channels (matches your original script)
    img_rgb = Image.merge("RGB", (img, img, img))
    img_arr = np.asarray(img_rgb)

    h, w, c = img_arr.shape
    chw = img_arr.transpose(2, 0, 1).reshape(-1).astype(np.double)

    labels = np.zeros((h, w), dtype=np.int32)
    numlabels = np.zeros(1, dtype=np.int32)

    ffibuilder = FFI()
    pinp = ffibuilder.cast("double*", ffibuilder.from_buffer(chw))
    plabels = ffibuilder.cast("int*", ffibuilder.from_buffer(labels.reshape(-1)))
    pnumlabels = ffibuilder.cast("int*", ffibuilder.from_buffer(numlabels))

    start = timer()
    SNIC_main(pinp, w, h, c, num_superpixels, compactness, do_rgb_to_lab, plabels, pnumlabels)
    _ = timer() - start  # available for optional logging

    return labels, int(numlabels[0])


def segment_snic(
    img_path: str | Path,
    num_superpixels: int = DEFAULT_NUM_SUPERPIXELS,
    compactness: float = DEFAULT_COMPACTNESS,
    do_rgb_to_lab: bool = DEFAULT_DO_RGB_TO_LAB,
    downscale: int = 4,
) -> tuple[np.ndarray, int]:
    img = Image.open(str(img_path)).convert("L")
    return _segment_snic_pil(
        img,
        num_superpixels=num_superpixels,
        compactness=compactness,
        do_rgb_to_lab=do_rgb_to_lab,
        downscale=downscale,
    )


def segment_snic_array(
    img_array: np.ndarray,
    num_superpixels: int = DEFAULT_NUM_SUPERPIXELS,
    compactness: float = DEFAULT_COMPACTNESS,
    do_rgb_to_lab: bool = DEFAULT_DO_RGB_TO_LAB,
    downscale: int = 4,
) -> tuple[np.ndarray, int]:
    img = Image.fromarray(img_array.astype(np.uint8), mode="L")
    return _segment_snic_pil(
        img,
        num_superpixels=num_superpixels,
        compactness=compactness,
        do_rgb_to_lab=do_rgb_to_lab,
        downscale=downscale,
    )


def make_exp_name(model_name: str, dataset: str = "substrate") -> str:
    """Match exp naming convention: <model>_<backbone>_<dataset>."""
    model_name = model_name.lower().strip()

    backbone_map = {
        "fcn8s": "vgg16",
        "fcn32s": "vgg16",
        "deeplabv3": "resnet50",
        "psp": "resnet50",
        "denseaspp": "densenet121",
    }
    if model_name not in backbone_map:
        raise ValueError(
            f"Unknown SEgSP_MODEL='{model_name}'. Expected one of: {sorted(backbone_map.keys())}"
        )
    backbone = backbone_map[model_name]
    return f"{model_name}_{backbone}_{dataset}"


def colorize_refined(refined: np.ndarray, raw_pred: np.ndarray) -> np.ndarray:
    """Create an RGB visualization image of the refined prediction."""
    rgb = np.zeros((*refined.shape, 3), dtype=np.uint8)
    pred_mask = raw_pred > 0

    rgb[np.logical_and(pred_mask, refined == 1)] = [0, 255, 0]
    rgb[np.logical_and(pred_mask, refined == 2)] = [0, 0, 255]
    rgb[np.logical_and(pred_mask, refined == 3)] = [0, 255, 255]
    rgb[np.logical_and(pred_mask, refined == 4)] = [255, 165, 0]
    rgb[np.logical_and(pred_mask, refined == 5)] = [255, 255, 0]
    return rgb


def make_overlay(base_gray: np.ndarray, refined_rgb: np.ndarray, valid_mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend the refined prediction over the grayscale source image."""
    if base_gray.ndim != 2:
        raise ValueError(f"Expected grayscale base image, got shape {base_gray.shape}")

    base_rgb = np.repeat(base_gray[..., None], 3, axis=2).astype(np.uint8)
    overlay = base_rgb.copy()
    overlay[valid_mask] = np.clip(
        (1.0 - alpha) * base_rgb[valid_mask].astype(np.float32) + alpha * refined_rgb[valid_mask].astype(np.float32),
        0,
        255,
    ).astype(np.uint8)
    return overlay


def refine_tiled(
    img_np: np.ndarray,
    rawp_np: np.ndarray,
    tile_size: int,
    snic_downscale: int,
) -> np.ndarray:
    """Refine prediction tile-by-tile so large orthomosaic parts do not require a single massive SNIC run."""
    height, width = rawp_np.shape
    refined_full = np.zeros_like(rawp_np, dtype=np.uint8)

    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            img_tile = img_np[y : y + tile_size, x : x + tile_size]
            raw_tile = rawp_np[y : y + tile_size, x : x + tile_size]
            if img_tile.size == 0 or raw_tile.size == 0:
                continue

            sp_map, _ = segment_snic_array(
                img_tile,
                num_superpixels=DEFAULT_NUM_SUPERPIXELS,
                downscale=snic_downscale,
            )
            target_size = (sp_map.shape[1], sp_map.shape[0])
            raw_small = cv2.resize(raw_tile, target_size, interpolation=cv2.INTER_NEAREST)
            refined_small = doing_majority_voting.smooth_with_superpixel_mode(raw_small, sp_map).astype(np.uint8)

            if refined_small.shape != raw_tile.shape:
                refined_tile = cv2.resize(
                    refined_small,
                    (raw_tile.shape[1], raw_tile.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            else:
                refined_tile = refined_small

            refined_full[y : y + raw_tile.shape[0], x : x + raw_tile.shape[1]] = refined_tile

    return refined_full


def aggregate_metrics(all_gt: list[np.ndarray], all_pred: list[np.ndarray]) -> None:
    """Print confusion matrix + per-class metrics computed from the aggregated CM."""
    gt_concat = np.concatenate(all_gt)
    pred_concat = np.concatenate(all_pred)

    cm = confusion_matrix(gt_concat, pred_concat, labels=LABELS_TO_INCLUDE)

    print("Confusion Matrix (Aggregated):")
    print("Rows: Ground Truth, Columns: Prediction")
    print(cm)

    for i, label in enumerate(LABELS_TO_INCLUDE):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp

        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)

        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        f2 = 5 * precision * recall / (4 * precision + recall + 1e-6)

        class_name = CLASS_NAMES.get(label, f"cls{label}")
        print(
            f"Aggregate {class_name} -> "
            f"P: {precision:.4f}, R: {recall:.4f}, F1: {f1:.4f}, F2: {f2:.4f}"
        )

    correct = np.trace(cm)
    total = cm.sum()
    accuracy = correct / (total + 1e-6)
    print(f"\nOverall Accuracy: {accuracy:.4f}")


def main() -> None:
    """Run refinement over all supported test images in the input folder."""
    script_path = Path(__file__).resolve()
    repo_root = None
    for parent in script_path.parents:
        if (parent / "scripts").exists() and (parent / "core").exists():
            repo_root = parent
            break
    if repo_root is None:
        raise RuntimeError("Could not resolve repository root from script location.")

    model_name = os.getenv("SEgSP_MODEL", "").strip()
    if not model_name:
        raise EnvironmentError(
            "SEgSP_MODEL is not set. Example:\n"
            "  export SEgSP_MODEL=deeplabv3\n"
            "  python SNICdemo.py"
        )

    exp_name = make_exp_name(model_name, dataset="substrate")
    if PRED_ONLY:
        exp_name = exp_name + "_predonly"

    snic_downscale = max(1, int(os.getenv("SEgSP_SNIC_DOWNSCALE", str(DEFAULT_SNIC_DOWNSCALE))))
    refinement_tile_size = max(0, int(os.getenv("SEgSP_REFINEMENT_TILE_SIZE", str(DEFAULT_REFINEMENT_TILE_SIZE))))

    out_dir = (repo_root / "superpixel_refinement" / exp_name).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_folder = (repo_root / "runs" / exp_name).resolve()

    image_dir_env = os.getenv("SEgSP_IMAGE_DIR", "").strip()
    label_dir_env = os.getenv("SEgSP_LABEL_DIR", "").strip()

    image_folder = Path(image_dir_env).resolve() if image_dir_env else (repo_root / "test_images" / "label_removed_images").resolve()
    gt_folder = Path(label_dir_env).resolve() if label_dir_env else (repo_root / "test_images" / "label_removed_labels").resolve()

    image_paths = [
        p
        for p in sorted(image_folder.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    if not image_paths:
        raise FileNotFoundError(f"No supported image files found in: {image_folder}")

    all_gt: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    for img_path in image_paths:
        test_filename = img_path.name
        output_stem = img_path.stem
        gt_path = gt_folder / test_filename

        raw_pred_name = f"{output_stem}_raw.png"
        raw_pred_path = pred_folder / raw_pred_name

        if not raw_pred_path.exists():
            raise FileNotFoundError(
                f"Missing raw prediction: {raw_pred_path}\n"
                f"Expected naming: {test_filename} -> {raw_pred_name}"
            )

        img = Image.open(str(img_path)).convert("L")
        rawp = Image.open(str(raw_pred_path)).convert("L")

        img_np = np.array(img, dtype=np.uint8)
        rawp_np = np.array(rawp, dtype=np.uint8)

        gt_np = None
        if not PRED_ONLY:
            if not gt_path.exists():
                raise FileNotFoundError(f"Missing GT label: {gt_path}")
            gt_np = np.array(Image.open(str(gt_path)).convert("L"), dtype=np.uint8)

        if refinement_tile_size > 0:
            refined = refine_tiled(img_np, rawp_np, refinement_tile_size, snic_downscale)
            rgb = colorize_refined(refined, rawp_np)
            overlay = make_overlay(img_np, rgb, refined > 0)
            gt_eval = gt_np
        else:
            sp_map, _ = segment_snic(
                img_path,
                num_superpixels=DEFAULT_NUM_SUPERPIXELS,
                downscale=snic_downscale,
            )
            target_size = (sp_map.shape[1], sp_map.shape[0])

            img_small = np.array(Image.fromarray(img_np).resize(target_size, Image.BILINEAR))
            rawp_small = cv2.resize(rawp_np, target_size, interpolation=cv2.INTER_NEAREST)
            gt_small = cv2.resize(gt_np, target_size, interpolation=cv2.INTER_NEAREST) if gt_np is not None else None
            refined_small = doing_majority_voting.smooth_with_superpixel_mode(rawp_small, sp_map).astype(np.uint8)

            if UPSAMPLE_REFINED_TO_INPUT:
                refined = cv2.resize(
                    refined_small,
                    (rawp_np.shape[1], rawp_np.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                rgb = colorize_refined(refined, rawp_np)
                overlay = make_overlay(img_np, rgb, refined > 0)
                gt_eval = gt_np
            else:
                refined = refined_small
                rgb = colorize_refined(refined, rawp_small)
                overlay = make_overlay(img_small, rgb, refined > 0)
                gt_eval = gt_small

        Image.fromarray(refined.astype(np.uint8)).save(str(out_dir / f"{output_stem}_raw.png"))
        Image.fromarray(rgb).save(str(out_dir / f"{output_stem}.png"))
        Image.fromarray(overlay).save(str(out_dir / f"{output_stem}_overlay.png"))

        if not PRED_ONLY and gt_eval is not None:
            valid = (gt_eval > 0) | (refined > 0)
            y_true = gt_eval[valid]
            y_pred = refined[valid]
            all_gt.append(y_true)
            all_pred.append(y_pred)

    if not PRED_ONLY:
        aggregate_metrics(all_gt, all_pred)


if __name__ == "__main__":
    main()
