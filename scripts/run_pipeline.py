#!/usr/bin/env python3
"""Unified inference pipeline for sonar substrate segmentation.

Modes
-----
- predict-eval: run prediction and compute metrics against labels
- predict: run prediction only
- refine: run SNIC superpixel refinement on raw predictions
"""

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torchvision import transforms

import matplotlib.pyplot as plt


CUR_DIR = Path(__file__).resolve().parent
REPO_ROOT = CUR_DIR.parent
sys.path.append(str(REPO_ROOT))

from core.models.model_zoo import get_segmentation_model


PALETTE = np.array(
    [
        [0, 0, 0],       # 0 background
        [0, 255, 0],     # 1 shadow
        [0, 0, 255],     # 2 fine
        [0, 255, 255],   # 3 boulder
        [255, 165, 0],   # 4 rocky fine
    ],
    dtype=np.uint8,
)
CLASS_NAMES = ["Shadow", "Fine", "Boulder", "Rocky Fine"]
SUPPORTED_MODELS = ["fcn8s", "fcn32s", "deeplabv3", "psp", "denseaspp"]
DEFAULT_BACKBONES = {
    "fcn8s": "vgg16",
    "fcn32s": "vgg16",
    "deeplabv3": "resnet50",
    "psp": "resnet50",
    "denseaspp": "densenet121",
}


@dataclass
class PredictOutputs:
    raw_dir: Path
    viz_dir: Path
    metrics_dir: Path
    exp_dir: Path
    filenames: List[str]


def _normalize_gray_tensor(img: Image.Image) -> torch.Tensor:
    tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485], [0.229]),
        ]
    )
    return tfm(img.convert("L"))


def _build_model(args) -> torch.nn.Module:
    batch_norm = nn.BatchNorm2d
    model = get_segmentation_model(
        model=args.model,
        dataset="substrate",
        backbone=args.backbone,
        aux=args.aux,
        pretrained=False,
        pretrained_base=False,
        local_rank=0,
        norm_layer=batch_norm,
    )
    loaded = torch.load(args.checkpoint, map_location="cpu")
    state = _extract_state_dict(loaded)
    model.load_state_dict(state, strict=False)
    return model


def _extract_state_dict(loaded_obj):
    """Support common checkpoint formats and DDP key prefixes."""
    state = loaded_obj

    if isinstance(loaded_obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "weights"):
            candidate = loaded_obj.get(key)
            if isinstance(candidate, dict):
                state = candidate
                break

    if not isinstance(state, dict):
        raise ValueError("Unsupported checkpoint format: expected a state_dict-like object.")

    keys = list(state.keys())
    if keys and all(isinstance(k, str) and k.startswith("module.") for k in keys):
        state = {k[len("module."):]: v for k, v in state.items()}

    return state


def _make_exp_name(model: str, backbone: str) -> str:
    return f"{model}_{backbone}_substrate"


def _collect_images(images_dir: Path) -> List[Path]:
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    imgs = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}])
    if not imgs:
        raise FileNotFoundError(f"No images found in: {images_dir}")
    return imgs


def _tile_coords(h: int, w: int, tile_size: int, overlap: int) -> List[Tuple[int, int]]:
    stride = tile_size - overlap
    if stride <= 0:
        raise ValueError("tile_size must be greater than overlap")
    coords = []
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            coords.append((y, x))
    return coords


def _predict_single(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    device: torch.device,
    tile_size: int,
    overlap: int,
    num_classes: int = 5,
) -> np.ndarray:
    c, h, w = image_tensor.shape
    assert c == 1, "Expected grayscale input tensor with one channel."

    vote_counts = np.zeros((num_classes, h, w), dtype=np.uint16)
    coords = _tile_coords(h, w, tile_size, overlap)

    with torch.no_grad():
        for (y, x) in coords:
            patch = image_tensor[:, y : y + tile_size, x : x + tile_size]
            pad_bottom = max(0, tile_size - patch.shape[1])
            pad_right = max(0, tile_size - patch.shape[2])
            if pad_bottom > 0 or pad_right > 0:
                patch = F.pad(patch, (0, pad_right, 0, pad_bottom), value=0)

            logits = model(patch.unsqueeze(0).to(device))
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            pred = logits.argmax(dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)

            h_eff = min(tile_size, h - y)
            w_eff = min(tile_size, w - x)
            pred_crop = pred[:h_eff, :w_eff]

            for cls in range(num_classes):
                vote_counts[cls, y : y + h_eff, x : x + w_eff] += (pred_crop == cls)

    return np.argmax(vote_counts, axis=0).astype(np.uint8)


def _save_prediction_outputs(pred: np.ndarray, raw_path: Path, viz_path: Path) -> None:
    raw_img = Image.fromarray(pred.astype(np.uint8), mode="L")
    color_img = Image.fromarray(PALETTE[pred], mode="RGB")
    raw_img.save(raw_path)
    color_img.save(viz_path)


def _compute_metrics_for_prediction(pred: np.ndarray, label_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    gt = np.array(Image.open(label_path).convert("L"), dtype=np.uint8)
    if gt.shape != pred.shape:
        raise ValueError(f"Label shape {gt.shape} does not match prediction shape {pred.shape} for {label_path.name}")

    mask = gt != 0
    y_true = gt[mask]
    y_pred = pred[mask]
    return y_true, y_pred


def _write_metrics(y_true_all: List[np.ndarray], y_pred_all: List[np.ndarray], metrics_dir: Path) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)

    cm_full = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    cm = cm_full[1:, :]  # rows are GT classes 1..4, columns are predicted 0..4
    acc = np.trace(cm[:, 1:]) / (cm.sum() + 1e-9)

    txt_path = metrics_dir / "metrics.txt"
    with txt_path.open("w", encoding="utf-8") as f:
        f.write(f"Overall Accuracy: {acc:.6f}\n")
        f.write("Confusion Matrix (rows=GT 1..4, cols=Pred 0..4)\n")
        f.write(np.array2string(cm))
        f.write("\n")
        for i, class_name in enumerate(CLASS_NAMES):
            pred_col = i + 1
            tp = cm[i, pred_col]
            fp = cm[:, pred_col].sum() - tp
            fn = cm[i, :].sum() - tp
            precision = tp / (tp + fp + 1e-9)
            recall = tp / (tp + fn + 1e-9)
            f1 = 2 * precision * recall / (precision + recall + 1e-9)
            f.write(f"{class_name}: P={precision:.6f} R={recall:.6f} F1={f1:.6f}\n")

    disp = ConfusionMatrixDisplay(confusion_matrix=cm[:, 1:], display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=True)
    plt.tight_layout()
    fig.savefig(metrics_dir / "confusion_matrix.png", dpi=300)
    plt.close(fig)


def run_prediction(args, with_eval: bool) -> PredictOutputs:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    exp_name = _make_exp_name(args.model, args.backbone)
    exp_dir = Path(args.output_root) / exp_name
    raw_dir = exp_dir / "raw"
    viz_dir = exp_dir / "viz"
    metrics_dir = exp_dir / "metrics"
    raw_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    model = _build_model(args).to(device)
    model.eval()

    image_paths = _collect_images(Path(args.images_dir))
    y_true_all = []
    y_pred_all = []
    processed = []

    for img_path in image_paths:
        image = Image.open(img_path).convert("L")
        image_tensor = _normalize_gray_tensor(image)
        pred = _predict_single(
            model=model,
            image_tensor=image_tensor,
            device=device,
            tile_size=args.tile_size,
            overlap=args.overlap,
        )

        stem = img_path.stem
        raw_path = raw_dir / f"{stem}_raw.png"
        viz_path = viz_dir / f"{stem}.png"
        _save_prediction_outputs(pred, raw_path, viz_path)
        processed.append(img_path.name)

        if with_eval:
            label_path = Path(args.labels_dir) / img_path.name
            if not label_path.exists():
                raise FileNotFoundError(f"Missing label for {img_path.name}: {label_path}")
            y_true, y_pred = _compute_metrics_for_prediction(pred, label_path)
            y_true_all.append(y_true)
            y_pred_all.append(y_pred)

    if with_eval:
        if not y_true_all:
            raise RuntimeError("No labeled samples were evaluated.")
        _write_metrics(y_true_all, y_pred_all, metrics_dir)

    return PredictOutputs(
        raw_dir=raw_dir,
        viz_dir=viz_dir,
        metrics_dir=metrics_dir,
        exp_dir=exp_dir,
        filenames=processed,
    )


def _import_snic():
    snic_dir = REPO_ROOT / "SNIC-master" / "SNIC-master" / "snic_python_interface"
    if str(snic_dir) not in sys.path:
        sys.path.insert(0, str(snic_dir))
    try:
        from _snic.lib import SNIC_main  # type: ignore
        import doing_majority_voting  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "SNIC library not available. Compile it first:\n"
            "  cd SNIC-master/SNIC-master/snic_python_interface\n"
            "  python compile_snic_lib.py"
        ) from exc
    return SNIC_main, doing_majority_voting


def _segment_snic_gray(image_path: Path, snic_main, num_superpixels: int, compactness: float, downscale: int) -> np.ndarray:
    from cffi import FFI

    img = Image.open(image_path).convert("L")
    if downscale > 1:
        img = img.resize((img.width // downscale, img.height // downscale), resample=Image.BILINEAR)
    img_rgb = Image.merge("RGB", (img, img, img))
    img_arr = np.asarray(img_rgb)

    h, w, c = img_arr.shape
    chw = img_arr.transpose(2, 0, 1).reshape(-1).astype(np.double)
    labels = np.zeros((h, w), dtype=np.int32)
    numlabels = np.zeros(1, dtype=np.int32)

    ffi = FFI()
    pinp = ffi.cast("double*", ffi.from_buffer(chw))
    plabels = ffi.cast("int*", ffi.from_buffer(labels.reshape(-1)))
    pnumlabels = ffi.cast("int*", ffi.from_buffer(numlabels))
    snic_main(pinp, w, h, c, num_superpixels, compactness, False, plabels, pnumlabels)
    return labels


def run_refinement(args, pred_dir: Optional[Path] = None) -> Path:
    snic_main, majority = _import_snic()

    if pred_dir is None:
        exp_name = _make_exp_name(args.model, args.backbone)
        pred_dir = Path(args.output_root) / exp_name / "raw"
    if not pred_dir.exists():
        raise FileNotFoundError(f"Prediction directory not found: {pred_dir}")

    refined_dir = pred_dir.parent / "refined"
    refined_dir.mkdir(parents=True, exist_ok=True)

    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir) if args.labels_dir else None
    y_true_all = []
    y_pred_all = []

    for img_path in _collect_images(images_dir):
        stem = img_path.stem
        raw_pred_path = pred_dir / f"{stem}_raw.png"
        if not raw_pred_path.exists():
            raise FileNotFoundError(f"Missing raw prediction: {raw_pred_path}")

        raw_pred = np.array(Image.open(raw_pred_path).convert("L"), dtype=np.uint8)
        gt = None
        if labels_dir:
            gt_path = labels_dir / img_path.name
            if gt_path.exists():
                gt = np.array(Image.open(gt_path).convert("L"), dtype=np.uint8)

        sp_map = _segment_snic_gray(
            image_path=img_path,
            snic_main=snic_main,
            num_superpixels=args.num_superpixels,
            compactness=args.compactness,
            downscale=args.downscale,
        )
        target_size = (raw_pred.shape[1], raw_pred.shape[0])
        sp_resized = np.array(Image.fromarray(sp_map.astype(np.int32)).resize(target_size, resample=Image.NEAREST))
        refined = majority.smooth_with_superpixel_mode(raw_pred, sp_resized).astype(np.uint8)

        Image.fromarray(refined, mode="L").save(refined_dir / f"{stem}_refined_raw.png")
        Image.fromarray(PALETTE[refined], mode="RGB").save(refined_dir / f"{stem}_refined.png")

        if gt is not None:
            mask = gt != 0
            y_true_all.append(gt[mask])
            y_pred_all.append(refined[mask])

    if y_true_all and y_pred_all:
        metrics_dir = pred_dir.parent / "metrics"
        _write_metrics(y_true_all, y_pred_all, metrics_dir / "refined")

    return refined_dir


def _add_common_predict_args(sub):
    sub.add_argument("--model", type=str, required=True, choices=SUPPORTED_MODELS)
    sub.add_argument("--backbone", type=str, default=None)
    sub.add_argument("--checkpoint", type=str, required=True)
    sub.add_argument("--images-dir", type=str, required=True)
    sub.add_argument("--output-root", type=str, default="runs")
    sub.add_argument("--tile-size", type=int, default=1024)
    sub.add_argument("--overlap", type=int, default=0)
    sub.add_argument("--aux", action="store_true", default=False)
    sub.add_argument("--no-cuda", action="store_true", default=False)
    sub.add_argument("--refine", action="store_true", default=False)
    sub.add_argument("--num-superpixels", type=int, default=3000)
    sub.add_argument("--compactness", type=float, default=1.0)
    sub.add_argument("--downscale", type=int, default=4)


def _add_refine_args(sub):
    sub.add_argument("--model", type=str, required=True, choices=SUPPORTED_MODELS)
    sub.add_argument("--backbone", type=str, default=None)
    sub.add_argument("--images-dir", type=str, required=True)
    sub.add_argument("--pred-dir", type=str, default=None, help="Directory containing *_raw.png predictions.")
    sub.add_argument("--labels-dir", type=str, default=None, help="Optional labels for refined evaluation.")
    sub.add_argument("--output-root", type=str, default="runs")
    sub.add_argument("--num-superpixels", type=int, default=3000)
    sub.add_argument("--compactness", type=float, default=1.0)
    sub.add_argument("--downscale", type=int, default=4)


def parse_args():
    parser = argparse.ArgumentParser(description="Unified SegSP inference pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    pred_eval = subparsers.add_parser("predict-eval", help="Run prediction and evaluation")
    _add_common_predict_args(pred_eval)
    pred_eval.add_argument("--labels-dir", type=str, required=True)

    pred_only = subparsers.add_parser("predict", help="Run prediction only")
    _add_common_predict_args(pred_only)

    refine = subparsers.add_parser("refine", help="Run superpixel refinement on raw predictions")
    _add_refine_args(refine)

    return parser.parse_args()


def _resolve_backbone(args):
    if args.backbone is None:
        args.backbone = DEFAULT_BACKBONES[args.model]


def main():
    args = parse_args()
    _resolve_backbone(args)

    if args.command in {"predict", "predict-eval"}:
        outputs = run_prediction(args, with_eval=(args.command == "predict-eval"))
        print(f"Prediction outputs saved to: {outputs.exp_dir}")
        if args.command == "predict-eval":
            print(f"Metrics saved to: {outputs.metrics_dir}")
        if args.refine:
            refined_dir = run_refinement(args, pred_dir=outputs.raw_dir)
            print(f"Refined outputs saved to: {refined_dir}")
    elif args.command == "refine":
        pred_dir = Path(args.pred_dir) if args.pred_dir else None
        refined_dir = run_refinement(args, pred_dir=pred_dir)
        print(f"Refined outputs saved to: {refined_dir}")
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()