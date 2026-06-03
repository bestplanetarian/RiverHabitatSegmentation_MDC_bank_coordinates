#!/usr/bin/env python3
"""Simple orchestrator: inference (eval.py) then optional bank overlay and SNIC refinement."""

import argparse
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

scripts_dir = Path(__file__).resolve().parent
repo_root = scripts_dir.parent
if str(repo_root) not in sys.path:
    sys.path.append(str(repo_root))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from core.models.deeplabv3 import DeepLabV3
from core.utils.visualize import substratepallete

Image.MAX_IMAGE_PIXELS = None


BACKBONE_MAP = {
    "fcn8s": "vgg16",
    "fcn32s": "vgg16",
    "deeplabv3": "resnet50",
    "psp": "resnet50",
    "denseaspp": "densenet121",
}

MODEL_WEIGHT_NAME = {
    "fcn8s": "fcn8s_vgg16_substrate_fcn8_best_substrateshadow_train2.pth",
    "fcn32s": "fcn32s_vgg16_substrate_fcn32_best_substrateshadow_train2.pth",
    "deeplabv3": "deeplabv3_resnet50_substrate_deeplabv3_best_substrateshadow_model2.pth",
    "psp": "psp_resnet50_substrate_pspnet_best_substrateshadow_train2.pth",
    "denseaspp": "denseaspp_densenet121_substrate_denseaspp_best_substrateshadow_train2.pth",
}

DEFAULT_BANK_CHECKPOINT = "Trained_weight/deeplabv3_resnet50_substrate_weight_bal_deeplab_accuracy_1024x1024_bankonly.pth"
DEFAULT_BANK_MODEL = "deeplabv3"
DEFAULT_BANK_BACKBONE = "resnet50"
DEFAULT_BANK_OUTPUT_INDEX = 5
BANK_PALETTE = substratepallete + [255, 255, 0]
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
DEFAULT_LARGE_IMAGE_MAX_PIXELS = 178_956_970


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference, optional bank overlay, then superpixel refinement")
    parser.add_argument("--model", required=True, choices=sorted(BACKBONE_MAP.keys()))
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--dataset", default="substrate")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--checkpoint", default=None, help="Direct checkpoint file path (.pth). Preferred.")
    parser.add_argument("--images-dir", default="test_images/label_removed_images", help="Input image directory")
    parser.add_argument("--labels-dir", default="test_images/label_removed_labels", help="Label directory (used for evaluation)")
    parser.add_argument("--log-dir", default="test_log_results")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--pred-only", action="store_true", default=False)
    parser.add_argument("--whole-mosaic", "--whole_mosaic", dest="whole_mosaic", action="store_true", default=False, help="Run the whole orthomosaic pipeline when used together with --pred-only.")
    parser.add_argument("--no-cuda", action="store_true", default=False)
    parser.add_argument("--bank-checkpoint", default=DEFAULT_BANK_CHECKPOINT, help="Checkpoint for bank-only overlay model.")
    parser.add_argument("--bank-class-index", type=int, default=1, help="Bank class in the bank-only model output. Default: 1.")
    parser.add_argument("--bank-output-index", type=int, default=DEFAULT_BANK_OUTPUT_INDEX, help="Label index written into the merged substrate prediction for bank pixels.")
    parser.add_argument("--bank-model", default=DEFAULT_BANK_MODEL, choices=[DEFAULT_BANK_MODEL], help="Architecture for the bank-only overlay model.")
    parser.add_argument("--bank-backbone", default=DEFAULT_BANK_BACKBONE, help="Backbone for the bank-only overlay model.")
    parser.add_argument("--skip-bank-overlay", action="store_true", default=False, help="Disable bank overlay even in pred-only mode.")
    parser.add_argument("--snic-downscale", type=int, default=None, help="Override the SNIC internal downscale factor. Use 1 to refine at full image resolution.")
    parser.add_argument("--refinement-tile-size", type=int, default=0, help="Optional tile size for SNIC refinement. Use 1024 to refine large orthomosaic parts tile-by-tile.")
    parser.add_argument("--upsample-refined-to-input", action="store_true", default=False, help="Upsample SNIC refined outputs back to the input image size after any internal downscale.")
    parser.add_argument("--large-input-scale-divisor", type=int, default=4, help="If pred-only input images are larger than --large-input-max-pixels, downscale them by this divisor before inference. Default: 4.")
    parser.add_argument("--large-input-max-pixels", type=int, default=DEFAULT_LARGE_IMAGE_MAX_PIXELS, help="Pixel threshold that triggers pred-only input downscaling. Default matches Pillow's large-image warning limit.")
    parser.add_argument("--orthomosaic-path", default=None, help="Single orthomosaic .tif path used by --whole-mosaic.")
    parser.add_argument("--orthomosaic-dir", default="tif-files", help="Directory searched by --whole-mosaic when --orthomosaic-path is not provided.")
    parser.add_argument("--max-part-dim", type=int, default=10000, help="Whole-mosaic split threshold. If width/height exceed this value, the orthomosaic is split into equal large parts.")
    parser.add_argument("--geotiff-python-exe", default=None, help="Optional Python interpreter with GDAL/osgeo support for whole-mosaic preparation and stitching.")
    return parser.parse_args()


def _resolve_existing_dir(repo_root: Path, user_path: str, fallbacks):
    p = Path(user_path)
    if not p.is_absolute():
        p = (repo_root / p).resolve()
    if p.exists():
        return p

    for fb in fallbacks:
        cand = (repo_root / fb).resolve()
        if cand.exists():
            return cand
    return p


def _resolve_existing_path(repo_root: Path, user_path: str | None, fallbacks=()):
    if not user_path:
        user_path = ""

    p = Path(user_path)
    if not p.is_absolute():
        p = (repo_root / p).resolve()
    if p.exists():
        return p

    for fb in fallbacks:
        cand = (repo_root / fb).resolve()
        if cand.exists():
            return cand
    return p


def _list_input_images(images_dir: Path):
    return [
        p
        for p in sorted(images_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]


def _prepare_pred_only_inputs(args, repo_root: Path) -> tuple[Path, int]:
    if not args.pred_only:
        return Path(args.images_dir), 4

    source_dir = Path(args.images_dir)
    image_paths = _list_input_images(source_dir)
    if not image_paths:
        return source_dir, 4

    if args.large_input_scale_divisor <= 1:
        return source_dir, 4

    too_large = []
    for image_path in image_paths:
        with Image.open(image_path) as img:
            width, height = img.size
        if width * height > args.large_input_max_pixels:
            too_large.append((image_path, width, height))

    if not too_large:
        return source_dir, 4

    staged_dir = repo_root / "tmp_predonly_downscaled" / f"{source_dir.name}_div{args.large_input_scale_divisor}"
    if staged_dir.exists():
        shutil.rmtree(staged_dir)
    staged_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Large pred-only inputs detected ({len(too_large)} image(s) over {args.large_input_max_pixels} pixels). "
        f"Creating downscaled working copies in {staged_dir}."
    )

    large_lookup = {path: (width, height) for path, width, height in too_large}
    for image_path in image_paths:
        out_path = staged_dir / f"{image_path.stem}.png"
        with Image.open(image_path) as img:
            gray = img.convert("L")
            if image_path in large_lookup:
                width, height = large_lookup[image_path]
                new_size = (
                    max(1, width // args.large_input_scale_divisor),
                    max(1, height // args.large_input_scale_divisor),
                )
                gray = gray.resize(new_size, resample=Image.BILINEAR)
                print(f"Downscaled {image_path.name}: {width}x{height} -> {new_size[0]}x{new_size[1]}")
            gray.save(out_path)

    return staged_dir, 1


def _run_whole_mosaic_pipeline(args, repo_root: Path, scripts_dir: Path) -> None:
    orthomosaic_path = None
    images_path = Path(args.images_dir)
    if args.orthomosaic_path:
        orthomosaic_path = _resolve_existing_path(repo_root, args.orthomosaic_path)
    elif images_path.is_file() and images_path.suffix.lower() in {".tif", ".tiff"}:
        orthomosaic_path = images_path.resolve()

    cmd = [
        sys.executable,
        str(scripts_dir / "run_orthomosaic_pipeline.py"),
        "--model",
        args.model,
        "--backbone",
        args.backbone,
        "--checkpoint",
        args.checkpoint,
        "--orthomosaic-dir",
        str(_resolve_existing_dir(repo_root, args.orthomosaic_dir, fallbacks=["tif-files"])),
        "--max-part-dim",
        str(args.max_part_dim),
        "--bank-checkpoint",
        args.bank_checkpoint,
        "--bank-class-index",
        str(args.bank_class_index),
        "--bank-output-index",
        str(args.bank_output_index),
    ]
    if orthomosaic_path is not None:
        cmd.extend(["--orthomosaic-path", str(orthomosaic_path)])
    if args.no_cuda:
        cmd.append("--no-cuda")
    if args.geotiff_python_exe:
        cmd.extend(["--geotiff-python-exe", args.geotiff_python_exe])

    print("Running whole-mosaic pipeline:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(repo_root), check=True)


def _extract_state_dict(loaded_obj):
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


def _infer_bank_num_classes(state_dict):
    preferred_keys = [
        "head.block.4.weight",
        "head.block.4.bias",
        "module.head.block.4.weight",
        "module.head.block.4.bias",
    ]
    for key in preferred_keys:
        tensor = state_dict.get(key)
        if hasattr(tensor, "shape") and len(tensor.shape) >= 1:
            return int(tensor.shape[0])

    for key, tensor in reversed(list(state_dict.items())):
        if not hasattr(tensor, "shape"):
            continue
        if len(tensor.shape) in (1, 4) and key.startswith("head."):
            return int(tensor.shape[0])

    raise ValueError("Could not infer the bank model output class count from the checkpoint.")


def _normalize_gray_tensor(img: Image.Image) -> torch.Tensor:
    tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485], [0.229]),
        ]
    )
    return tfm(img.convert("L"))


def _split_image(image_tensor: torch.Tensor, patch_size: int):
    if image_tensor.dim() == 4 and image_tensor.size(0) == 1:
        image_tensor = image_tensor.squeeze(0)
    if image_tensor.dim() != 3:
        raise ValueError(f"Expected 3D tensor after squeeze, got {image_tensor.dim()}D")

    _, height, width = image_tensor.shape
    patches, coords = [], []

    for y in range(0, height, patch_size):
        for x in range(0, width, patch_size):
            patch = image_tensor[:, y : y + patch_size, x : x + patch_size]
            pad_bottom = max(0, patch_size - patch.shape[1])
            pad_right = max(0, patch_size - patch.shape[2])
            if pad_bottom > 0 or pad_right > 0:
                patch = F.pad(patch, (0, pad_right, 0, pad_bottom), value=0)
            patches.append(patch)
            coords.append((y, x))

    return patches, coords, height, width


def _reconstruct_prediction(pred_patches, coords, height: int, width: int, patch_size: int) -> np.ndarray:
    full_pred = np.zeros((height, width), dtype=np.uint8)

    for pred, (y, x) in zip(pred_patches, coords):
        if isinstance(pred, torch.Tensor):
            pred = pred.cpu().numpy()

        h_eff = min(patch_size, height - y)
        w_eff = min(patch_size, width - x)
        full_pred[y : y + h_eff, x : x + w_eff] = pred[:h_eff, :w_eff]

    return full_pred


def _predict_mask(model: nn.Module, image_path: Path, device: torch.device, patch_size: int) -> np.ndarray:
    image = Image.open(image_path).convert("L")
    image_tensor = _normalize_gray_tensor(image)
    image_for_mask = image_tensor.detach().cpu()

    if device.type == "cuda":
        image_tensor = image_tensor.cuda(non_blocking=True)

    patches, coords, height, width = _split_image(image_tensor, patch_size)
    pred_patches = []

    with torch.no_grad():
        for patch in patches:
            out = model(patch.unsqueeze(0).to(device))
            logits = out[0] if isinstance(out, (tuple, list)) else out
            pred_patch = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
            pred_patches.append(pred_patch)

    full_pred = _reconstruct_prediction(pred_patches, coords, height, width, patch_size)
    raw_img = image_for_mask.squeeze(0).numpy() * 0.229 + 0.485
    background_mask = raw_img <= (1.0 / 255.0)
    full_pred[background_mask] = 0
    return full_pred


def _colorize_mask(mask_np: np.ndarray, palette) -> Image.Image:
    mask = Image.fromarray(mask_np.astype(np.uint8))
    mask.putpalette(palette)
    return mask


def _make_overlay(image_path: Path, mask_np: np.ndarray, palette, alpha: float = 0.45) -> Image.Image:
    base = Image.open(image_path).convert("L")
    if base.size != (mask_np.shape[1], mask_np.shape[0]):
        base = base.resize((mask_np.shape[1], mask_np.shape[0]), resample=Image.BILINEAR)
    base_rgb = np.repeat(np.array(base, dtype=np.uint8)[..., None], 3, axis=2)
    color = np.array(_colorize_mask(mask_np, palette).convert("RGB"), dtype=np.uint8)
    valid = mask_np > 0
    overlay = base_rgb.copy()
    overlay[valid] = np.clip(
        (1.0 - alpha) * base_rgb[valid].astype(np.float32) + alpha * color[valid].astype(np.float32),
        0,
        255,
    ).astype(np.uint8)
    return Image.fromarray(overlay)


def _choose_bank_class(bank_predictions, bank_class_arg):
    bank_class = int(bank_class_arg)

    counts = Counter()
    for item in bank_predictions:
        counts.update(item["counts"])

    if counts:
        print(f"Using bank class index {bank_class}; bank-model valid-pixel counts were {dict(sorted(counts.items()))}")
    else:
        print(f"Using bank class index {bank_class}; bank-model produced no non-zero predictions on valid substrate pixels.")

    return bank_class


def _build_bank_model(args, checkpoint_path: Path, device: torch.device):
    loaded_obj = torch.load(checkpoint_path, map_location="cpu")
    state_dict = _extract_state_dict(loaded_obj)
    num_classes = _infer_bank_num_classes(state_dict)

    if args.bank_model != "deeplabv3":
        raise ValueError(f"Unsupported bank model architecture: {args.bank_model}")

    model = DeepLabV3(
        num_classes,
        backbone=args.bank_backbone,
        aux=False,
        pretrained_base=False,
        norm_layer=nn.BatchNorm2d,
    )
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    return model, num_classes


def _apply_bank_overlay(args, repo_root: Path, target_dir: Path, stage_label: str):
    if (not args.pred_only) or args.skip_bank_overlay:
        return

    bank_ckpt = _resolve_existing_path(repo_root, args.bank_checkpoint, fallbacks=[DEFAULT_BANK_CHECKPOINT])
    if not bank_ckpt.exists():
        print(f"Bank overlay checkpoint not found at {bank_ckpt}; skipping bank overlay.")
        return

    if not target_dir.exists():
        raise FileNotFoundError(f"Prediction directory not found for bank overlay: {target_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    bank_model, bank_num_classes = _build_bank_model(args, bank_ckpt, device)
    patch_size = 1024

    print(f"Running bank-only overlay model from: {bank_ckpt}")
    print(f"Bank-only model output classes: {bank_num_classes}")

    image_paths = _list_input_images(Path(args.images_dir))
    if not image_paths:
        raise FileNotFoundError(f"No supported image files found for bank overlay in: {args.images_dir}")

    bank_predictions = []
    for image_path in image_paths:
        base_raw_path = target_dir / f"{image_path.stem}_raw.png"
        if not base_raw_path.exists():
            raise FileNotFoundError(f"Base substrate prediction not found: {base_raw_path}")

        base_pred = np.array(Image.open(base_raw_path).convert("L"), dtype=np.uint8)
        bank_pred = _predict_mask(bank_model, image_path, device, patch_size)
        if bank_pred.shape != base_pred.shape:
            bank_pred = np.array(
                Image.fromarray(bank_pred.astype(np.uint8)).resize(
                    (base_pred.shape[1], base_pred.shape[0]),
                    resample=Image.NEAREST,
                ),
                dtype=np.uint8,
            )
        valid_mask = base_pred > 0

        counts = Counter()
        for cls in np.unique(bank_pred[valid_mask]):
            if int(cls) == 0:
                continue
            counts[int(cls)] += int(np.count_nonzero(valid_mask & (bank_pred == cls)))

        bank_predictions.append(
            {
                "image_path": image_path,
                "base_pred": base_pred,
                "bank_pred": bank_pred,
                "counts": counts,
            }
        )

    bank_class = _choose_bank_class(bank_predictions, args.bank_class_index)
    if bank_class is None:
        return

    for item in bank_predictions:
        image_path = item["image_path"]
        base_pred = item["base_pred"]
        bank_pred = item["bank_pred"]
        valid_mask = base_pred > 0
        bank_mask = valid_mask & (bank_pred == bank_class)

        combined = base_pred.copy()
        combined[bank_mask] = args.bank_output_index

        raw_path = target_dir / f"{image_path.stem}_raw.png"
        viz_path = target_dir / f"{image_path.stem}.png"
        overlay_path = target_dir / f"{image_path.stem}_overlay.png"
        Image.fromarray(combined.astype(np.uint8)).save(raw_path)
        _colorize_mask(combined, BANK_PALETTE).save(viz_path)
        _make_overlay(image_path, combined, BANK_PALETTE).save(overlay_path)

        print(
            f"Bank overlay applied after {stage_label} to {image_path.name}: "
            f"{int(np.count_nonzero(bank_mask))} pixels set to label {args.bank_output_index}."
        )


def _write_prediction_overlays(args, repo_root: Path):
    if not args.pred_only:
        return

    exp_name = f"{args.model}_{args.backbone}_{args.dataset}_predonly"
    pred_dir = repo_root / "runs" / exp_name
    image_paths = _list_input_images(Path(args.images_dir))

    for image_path in image_paths:
        raw_path = pred_dir / f"{image_path.stem}_raw.png"
        if not raw_path.exists():
            continue

        overlay_path = pred_dir / f"{image_path.stem}_overlay.png"
        mask_np = np.array(Image.open(raw_path).convert("L"), dtype=np.uint8)
        _make_overlay(image_path, mask_np, BANK_PALETTE).save(overlay_path)


def run_eval(args, scripts_dir: Path):
    cmd = [
        sys.executable,
        "eval.py",
        "--model", args.model,
        "--backbone", args.backbone,
        "--dataset", args.dataset,
        "--weights-dir", args.weights_dir,
        "--log-dir", args.log_dir,
        "--workers", str(args.workers),
        "--images-dir", args.images_dir,
    ]

    if (not args.pred_only) and args.labels_dir:
        cmd.extend(["--labels-dir", args.labels_dir])

    if args.checkpoint:
        cmd.extend(["--checkpoint", args.checkpoint])
    if args.pred_only:
        cmd.append("--pred-only")
    if args.no_cuda:
        cmd.append("--no-cuda")

    print("Running inference:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(scripts_dir), check=True)


def run_refinement(args, repo_root: Path, snic_downscale: int):
    snic_interface_dir = repo_root / "SNIC-master" / "SNIC-master" / "snic_python_interface"
    snic_extrafiles_dir = snic_interface_dir / "extrafiles"

    env = os.environ.copy()
    env["SEgSP_MODEL"] = args.model
    env["PRED_ONLY"] = "1" if args.pred_only else "0"
    env["SEgSP_IMAGE_DIR"] = args.images_dir
    env["SEgSP_LABEL_DIR"] = args.labels_dir
    env["SEgSP_SNIC_DOWNSCALE"] = str(max(1, int(snic_downscale)))
    env["SEgSP_REFINEMENT_TILE_SIZE"] = str(max(0, int(args.refinement_tile_size)))
    env["SEgSP_UPSAMPLE_REFINED_TO_INPUT"] = "1" if args.upsample_refined_to_input else "0"

    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(snic_interface_dir) + (os.pathsep + existing if existing else "")

    cmd = [sys.executable, "SNICdemo_predonly.py"]
    print("Running superpixel refinement:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(snic_extrafiles_dir), env=env, check=True)


def main():
    args = parse_args()
    if args.backbone is None:
        args.backbone = BACKBONE_MAP[args.model]

    weights_dir = _resolve_existing_dir(
        repo_root,
        args.weights_dir,
        fallbacks=["weights", "Trained_weights", "Trained_weight"],
    )
    log_dir = _resolve_existing_dir(repo_root, args.log_dir, fallbacks=["test_log_results"])
    images_dir = _resolve_existing_dir(repo_root, args.images_dir, fallbacks=["test_images/label_removed_images"])
    labels_dir = _resolve_existing_dir(repo_root, args.labels_dir, fallbacks=["test_images/label_removed_labels"])

    args.weights_dir = str(weights_dir)
    args.log_dir = str(log_dir)
    args.images_dir = str(images_dir)
    args.labels_dir = str(labels_dir)

    if args.whole_mosaic:
        if not args.pred_only:
            raise ValueError("--whole-mosaic currently supports only --pred-only mode.")
        if args.checkpoint:
            ckpt = Path(args.checkpoint)
            if not ckpt.is_absolute():
                ckpt = (repo_root / ckpt).resolve()
            if not ckpt.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
            args.checkpoint = str(ckpt)
        else:
            expected = weights_dir / MODEL_WEIGHT_NAME[args.model]
            if not expected.exists():
                raise FileNotFoundError(
                    "Pretrained checkpoint not found for whole-mosaic loader.\n"
                    f"Expected: {expected}\n"
                    "Either place this file there, or pass --checkpoint <your_file>."
                )
            args.checkpoint = str(expected)
        _run_whole_mosaic_pipeline(args, repo_root, scripts_dir)
        return

    prepared_images_dir, snic_downscale = _prepare_pred_only_inputs(args, repo_root)
    if args.snic_downscale is not None:
        snic_downscale = max(1, int(args.snic_downscale))
    args.images_dir = str(prepared_images_dir)

    if args.checkpoint:
        ckpt = Path(args.checkpoint)
        if not ckpt.is_absolute():
            ckpt = (repo_root / ckpt).resolve()
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        args.checkpoint = str(ckpt)
        print(f"Using direct checkpoint: {args.checkpoint}")
    else:
        expected = weights_dir / MODEL_WEIGHT_NAME[args.model]
        if not expected.exists():
            raise FileNotFoundError(
                "Pretrained checkpoint not found for model loader.\n"
                f"Expected: {expected}\n"
                "Either place this file there, or pass --checkpoint <your_file>."
            )
        print(f"Using model-store weights dir: {weights_dir}")

    if not Path(args.images_dir).exists():
        raise FileNotFoundError(f"Images directory not found: {args.images_dir}")
    if (not args.pred_only) and (not Path(args.labels_dir).exists()):
        raise FileNotFoundError(f"Labels directory not found: {args.labels_dir}")

    run_eval(args, scripts_dir)

    exp_name = f"{args.model}_{args.backbone}_{args.dataset}_predonly"
    pred_dir = repo_root / "runs" / exp_name
    _write_prediction_overlays(args, repo_root)
    run_refinement(args, repo_root, snic_downscale)
    refined_dir = repo_root / "superpixel_refinement" / exp_name
    _apply_bank_overlay(args, repo_root, refined_dir, "refinement")

    print("Pipeline complete: inference finished, superpixel refinement finished, then optional bank overlay finished.")


if __name__ == "__main__":
    main()


