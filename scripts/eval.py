from __future__ import print_function

"""eval.py (cleaned, minimal-change)

This script evaluates a trained segmentation model on the test split, saves:
- predicted mask visualization (.png)
- GT visualization (_mask.png)
- raw prediction grayscale (_raw.png)
- GT mask grayscale (_gt_msk.png)
and writes a log file with per-image pixel accuracy (computed from confusion matrix).

Design goals for this cleaned version
------------------------------------
- Keep the same CLI entry + behavior as your current eval.py
- Keep the same filenames / output folders so subprocess callers keep working
- Remove unused imports + large dead/commented blocks
- Avoid calling parse_args() again inside Evaluator.eval()
"""

import os
import sys

cur_path = os.path.abspath(os.path.dirname(__file__))
root_path = os.path.split(cur_path)[0]
sys.path.append(root_path)

import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from torchvision import transforms
from PIL import Image

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from core.data.dataloader import get_segmentation_dataset
from core.models.model_zoo import get_segmentation_model
from core.utils.distributed import (
    synchronize,
    get_rank,
    make_data_sampler,
    make_batch_data_sampler,
)
from core.utils.logger import setup_logger
from core.utils.visualize import get_color_pallete, substratepallete

from train import parse_args


# -----------------------------
# Helpers: tiling + stitching
# -----------------------------
def split_image(image_tensor: torch.Tensor, patch_size: int):
    """Split a tensor image into non-overlapping patches (with padding on edges).

    Args:
        image_tensor: [C,H,W] or [1,C,H,W]
        patch_size: int
    Returns:
        patches: list[Tensor] each [C,patch,patch]
        coords: list[(y,x)]
        H, W: original size
    """
    if image_tensor.dim() == 4 and image_tensor.size(0) == 1:
        image_tensor = image_tensor.squeeze(0)  # C x H x W
    if image_tensor.dim() != 3:
        raise ValueError(f"Expected 3D tensor after squeeze, got {image_tensor.dim()}D")

    C, H, W = image_tensor.shape
    patches, coords = [], []

    for y in range(0, H, patch_size):
        for x in range(0, W, patch_size):
            patch = image_tensor[:, y : y + patch_size, x : x + patch_size]

            pad_bottom = max(0, patch_size - patch.shape[1])
            pad_right = max(0, patch_size - patch.shape[2])
            if pad_bottom > 0 or pad_right > 0:
                # F.pad args: (pad_left, pad_right, pad_top, pad_bottom)
                patch = F.pad(patch, (0, pad_right, 0, pad_bottom), value=0)

            patches.append(patch)
            coords.append((y, x))

    return patches, coords, H, W


def reconstruct_image(pred_patches, coords, H: int, W: int, patch_size: int) -> np.ndarray:
    """Reconstruct a full-size prediction (H,W) from per-patch argmax masks."""
    full_pred = np.zeros((H, W), dtype=np.uint8)

    for pred, (y, x) in zip(pred_patches, coords):
        if isinstance(pred, torch.Tensor):
            pred = pred.cpu().numpy()

        h_eff = min(patch_size, H - y)
        w_eff = min(patch_size, W - x)
        full_pred[y : y + h_eff, x : x + w_eff] = pred[:h_eff, :w_eff]

    return full_pred



def _extract_state_dict(loaded_obj):
    """Support common checkpoint wrappers and DDP prefixes."""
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
# -----------------------------
# Evaluator
# -----------------------------
class Evaluator(object):
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # image transform: grayscale normalization (1-channel)
        input_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.485], [0.229]),
            ]
        )

        # dataset / dataloader
        dataset_mode = "test" if args.pred_only else "testval"
        data_kwargs = {
            "split": "test",
            "mode": dataset_mode,
            "transform": input_transform,
        }
        if args.dataset == "substrate":
            data_kwargs["images_dir"] = args.images_dir
            data_kwargs["labels_dir"] = args.labels_dir

        val_dataset = get_segmentation_dataset(args.dataset, **data_kwargs)
        val_sampler = make_data_sampler(val_dataset, False, args.distributed)
        val_batch_sampler = make_batch_data_sampler(val_sampler, images_per_batch=1)
        self.val_loader = data.DataLoader(
            dataset=val_dataset,
            batch_sampler=val_batch_sampler,
            num_workers=args.workers,
            pin_memory=True,
        )

        # create network
        BatchNorm2d = nn.SyncBatchNorm if args.distributed else nn.BatchNorm2d
        self.model = get_segmentation_model(
            model=args.model,
            dataset=args.dataset,
            backbone=args.backbone,
            aux=args.aux,
            pretrained=(args.checkpoint is None),
            pretrained_base=False,
            local_rank=args.local_rank,
            norm_layer=BatchNorm2d,
            root=args.weights_dir,
        ).to(self.device)

        if args.checkpoint is not None:
            state = _extract_state_dict(torch.load(args.checkpoint, map_location="cpu"))
            self.model.load_state_dict(state, strict=False)

        if args.distributed:
            self.model = nn.parallel.DistributedDataParallel(
                self.model, device_ids=[args.local_rank]
            )

        # keep original behavior: force CUDA if available and not disabled
        if (not getattr(args, "no_cuda", False)) and torch.cuda.is_available():
            self.model.to("cuda")

    @staticmethod
    def build_confusion_matrix_accuracy(pred_np: np.ndarray, target_tensor: torch.Tensor) -> float:
        """Compute single-image pixel accuracy using a 4-class confusion matrix (labels 1..4, ignoring 0)."""
        pred = pred_np.flatten()
        target = target_tensor.squeeze().cpu().numpy().astype(np.int64).flatten()

        mask = target != 0
        pred = pred[mask]
        target = target[mask]

        # shift to 0..3
        pred = pred - 1
        target = target - 1

        cm_local = confusion_matrix(target, pred, labels=np.arange(4))
        correct = np.trace(cm_local)
        total = cm_local.sum()
        return (correct / total) if total > 0 else 0.0

    @staticmethod
    def update_confusion_matrix(cm: np.ndarray, pred_np: np.ndarray, target_tensor: torch.Tensor) -> np.ndarray:
        """Accumulate confusion matrix for 4 foreground classes (1..4), ignoring background=0."""
        pred = pred_np.flatten()
        target = target_tensor.squeeze().cpu().numpy().astype(np.int64).flatten()

        mask = target != 0
        pred = pred[mask]
        target = target[mask]

        pred = pred - 1
        target = target - 1

        cm += confusion_matrix(target, pred, labels=np.arange(4))
        return cm

    def eval(self):
        self.model.eval()

        model = self.model.module if self.args.distributed else self.model

        logger.info("Start validation, Total sample: {:d}".format(len(self.val_loader)))

        patch_size = 512 if self.args.model == "denseaspp" else 1024

        cm = np.zeros((4, 4), dtype=np.int64)

        with torch.no_grad():
            for i, batch in enumerate(self.val_loader):
                if self.args.pred_only:
                    image, filename = batch
                    target = None
                else:
                    image, target, filename = batch

                image_for_mask = image.detach().cpu()
                if torch.cuda.is_available() and (not self.args.no_cuda):
                    image = image.cuda(non_blocking=True)

                patches, coords, H, W = split_image(image, patch_size)

                pred_patches = []
                for patch in patches:
                    out = model(patch.unsqueeze(0))
                    logits = out[0] if isinstance(out, (tuple, list)) else out
                    pred_patch = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
                    pred_patches.append(pred_patch)

                full_pred_np = reconstruct_image(pred_patches, coords, H, W, patch_size)

                if self.args.pred_only:
                    raw_img = image_for_mask.squeeze(0).squeeze(0).numpy() * 0.229 + 0.485
                    background_mask = raw_img <= (1.0 / 255.0)
                    full_pred_np[background_mask] = 0

                if not self.args.pred_only:
                    single_acc = self.build_confusion_matrix_accuracy(full_pred_np, target)
                    logger.info(
                        "Sample: {:d}, validation pixAcc: {:.3f}".format(i + 1, single_acc * 100)
                    )
                    cm = self.update_confusion_matrix(cm, full_pred_np, target)

                # Save outputs
                image_name = filename[0] if isinstance(filename, (list, tuple)) else filename
                name_base = os.path.splitext(image_name)[0]

                if self.args.pred_only:
                    mask = Image.fromarray(full_pred_np.astype(np.uint8))
                    mask.putpalette(substratepallete)
                    mask.save(os.path.join(outdir, name_base + ".png"))
                    Image.fromarray(full_pred_np.astype(np.uint8)).save(os.path.join(outdir, name_base + "_raw.png"))
                else:
                    mask, gt_img, raw, gt_msk = get_color_pallete(
                        full_pred_np, target, self.args.dataset
                    )
                    mask.save(os.path.join(outdir, name_base + ".png"))
                    gt_img.save(os.path.join(outdir, name_base + "_mask.png"))
                    raw.save(os.path.join(outdir, name_base + "_raw.png"))
                    gt_msk.save(os.path.join(outdir, name_base + "_gt_msk.png"))

        if not self.args.pred_only:
            overall_pixel_accuracy = np.diag(cm).sum() / (cm.sum() + 1e-9)
            print(f"overall_pixel_accuracy (from CM): {overall_pixel_accuracy:.4f}")

            classes = ["Shadow", "Fine", "Boulder", "Rocky Fine"]
            correct = np.diag(cm)
            gt_tot = cm.sum(axis=1)
            pr_tot = cm.sum(axis=0)

            for i_cls, class_name in enumerate(classes):
                prec = correct[i_cls] / (pr_tot[i_cls] + 1e-9)
                rec = correct[i_cls] / (gt_tot[i_cls] + 1e-9)
                f1 = 2 * prec * rec / (prec + rec + 1e-9)
                f2 = 5 * prec * rec / (4 * prec + rec + 1e-9)
                print(f"{class_name:12s}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}  F2={f2:.4f}")

            cm_percentage = cm.astype(np.float32) / (cm.sum() + 1e-9) * 100.0
            disp = ConfusionMatrixDisplay(confusion_matrix=cm_percentage, display_labels=classes)
            fig, ax = plt.subplots(figsize=(10, 10))
            disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=True)

            if ax.collections:
                cbar = ax.collections[0].colorbar
                cbar.set_label("Percentage (%)")
            else:
                print("Warning: No collections found in the axis. Colorbar may not be generated.")

            os.makedirs("../confusion_matrix", exist_ok=True)
            plt.savefig(f"../confusion_matrix/{self.args.model}_{self.args.backbone}.png")

        synchronize()


if __name__ == "__main__":
    args = parse_args()

    num_gpus = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
    args.distributed = num_gpus > 1

    if not args.no_cuda and torch.cuda.is_available():
        cudnn.benchmark = True
        args.device = "cuda"
    else:
        args.distributed = False
        args.device = "cpu"

    if args.distributed:
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
        synchronize()

    # Keep original output dir convention
    args.save_pred = True
    if args.save_pred:
        exp_name = "{}_{}_{}".format(args.model, args.backbone, args.dataset)
        if args.pred_only:
            exp_name = exp_name + "_predonly"
        outdir = "../runs/{}".format(exp_name)
        os.makedirs(outdir, exist_ok=True)

    logger = setup_logger(
        "Evaluation_log",
        args.log_dir,
        get_rank(),
        filename="{}_{}_{}.txt".format(args.model, args.backbone, args.dataset),
        mode="a+",
    )

    evaluator = Evaluator(args)
    evaluator.eval()
    torch.cuda.empty_cache()




