"""train.py (cleaned, minimal-change)

Light cleanup of your training script: keep the same CLI + training behavior,
but reduce clutter and make the file easier to read.

- Removed duplicate/unused imports
- Grouped constants/paths
- Kept parse_args() interface unchanged
- Kept Trainer logic (loss/optimizer/scheduler/checkpoint) essentially the same
"""

import argparse
import datetime
import os
import shutil
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.utils.data as data
from torchvision import transforms

from core.data.dataloader import get_segmentation_dataset
from core.models.model_zoo import get_segmentation_model
from core.utils.distributed import (
    get_rank,
    make_batch_data_sampler,
    make_data_sampler,
    reduce_loss_dict,
    synchronize,
)
from core.utils.logger import setup_logger
from core.utils.loss import get_segmentation_loss
from core.utils.lr_scheduler import WarmupPolyLR
from core.utils.score import SegmentationMetric


# ---------------------------------------------------------------------
# Repo path setup (kept from your original)
# ---------------------------------------------------------------------
cur_path = os.path.abspath(os.path.dirname(__file__))
root_path = os.path.split(cur_path)[0]
sys.path.append(root_path)


# ---------------------------------------------------------------------
# Plot output paths (kept as constants for easy editing)
# ---------------------------------------------------------------------
PLOT_DIR = "/home/swz45/Documents/awesome-semantic-segmentation-pytorch/awesome-semantic-segmentation-pytorch-master/matrix_linegraph"
MIU_PLOT_NAME = "denseaspp_miou_train2.png"
ACC_PLOT_NAME = "denseaspp_accuracy_train2.png"


def parse_args():
    parser = argparse.ArgumentParser(description="Semantic Segmentation Training With Pytorch")
    # model and dataset
    parser.add_argument(
        "--model",
        type=str,
        default="fcn",
        choices=[
            "fcn32s",
            "fcn16s",
            "fcn8s",
            "fcn",
            "psp",
            "deeplabv3",
            "deeplabv3_plus",
            "danet",
            "denseaspp",
            "bisenet",
            "encnet",
            "dunet",
            "icnet",
            "enet",
            "ocnet",
            "psanet",
            "cgnet",
            "espnet",
            "lednet",
            "dfanet",
            "swnet",
        ],
        help="model name (default: fcn32s)",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet50",
        choices=[
            "vgg16",
            "resnet18",
            "resnet50",
            "resnet101",
            "resnet152",
            "densenet121",
            "densenet161",
            "densenet169",
            "densenet201",
            "resnext101",
        ],
        help="backbone name (default: vgg16)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="pascal_voc",
        choices=["pascal_voc", "pascal_aug", "ade20k", "citys", "sbu", "substrate"],
        help="dataset name (default: pascal_voc)",
    )
    parser.add_argument("--base-size", type=int, default=520, help="base image size")
    parser.add_argument("--crop-size", type=int, default=480, help="crop image size")
    parser.add_argument("--workers", "-j", type=int, default=0, metavar="N", help="dataloader threads")

    # training hyper params
    parser.add_argument("--jpu", action="store_true", default=False, help="JPU")
    parser.add_argument("--use-ohem", type=bool, default=False, help="OHEM Loss for cityscapes dataset")
    parser.add_argument("--aux", action="store_true", default=False, help="Auxiliary loss")
    parser.add_argument("--aux-weight", type=float, default=0.4, help="auxiliary loss weight")
    parser.add_argument("--batch-size", type=int, default=4, metavar="N", help="input batch size for training")
    parser.add_argument("--start_epoch", type=int, default=0, metavar="N", help="start epochs (default:0)")
    parser.add_argument("--epochs", type=int, default=50, metavar="N", help="number of epochs to train")
    parser.add_argument("--lr", type=float, default=1e-4, metavar="LR", help="learning rate")
    parser.add_argument("--momentum", type=float, default=0.9, metavar="M", help="momentum")
    parser.add_argument("--weight-decay", type=float, default=1e-4, metavar="M", help="weight decay")
    parser.add_argument("--warmup-iters", type=int, default=0, help="warmup iters")
    parser.add_argument("--warmup-factor", type=float, default=1.0 / 3, help="lr = warmup_factor * lr")
    parser.add_argument("--warmup-method", type=str, default="linear", help="method of warmup")

    # cuda setting
    parser.add_argument("--no-cuda", action="store_true", default=False, help="disables CUDA training")
    parser.add_argument("--local_rank", type=int, default=0)

    # checkpoint and log
    parser.add_argument("--resume", type=str, default=None, help="path to resuming checkpoint if needed")
    parser.add_argument("--checkpoint", type=str, default=None, help="direct checkpoint path for inference/eval")
    parser.add_argument("--save-dir", default="../Trained_weight", help="Directory for saving checkpoint models")
    parser.add_argument("--save-epoch", type=int, default=10, help="save model every save-epoch")
    parser.add_argument("--log-dir", default="../test_log_results", help="Directory for saving logs")
    parser.add_argument("--log-iter", type=int, default=10, help="print log every log-iter")
    parser.add_argument("--weights-dir", default="../weights", help="Directory containing pretrained model weights")
    parser.add_argument("--images-dir", type=str, default=None, help="Optional image folder path for inference/eval")
    parser.add_argument("--labels-dir", type=str, default=None, help="Optional label folder path for evaluation")
    parser.add_argument("--pred-only", action="store_true", default=False, help="Run inference only without evaluation metrics")

    # evaluation during training
    parser.add_argument("--val-epoch", type=int, default=1, help="run validation every val-epoch")
    parser.add_argument("--skip-val", action="store_true", default=False, help="skip validation during training")
    args = parser.parse_args()

    # default settings for epochs, batch_size and lr (kept)
    if args.epochs is None:
        epoches = {
            "coco": 30,
            "pascal_aug": 80,
            "pascal_voc": 50,
            "pcontext": 80,
            "ade20k": 160,
            "citys": 120,
            "sbu": 160,
        }
        args.epochs = epoches[args.dataset.lower()]
    if args.lr is None:
        lrs = {
            "coco": 0.004,
            "pascal_aug": 0.001,
            "pascal_voc": 0.0001,
            "pcontext": 0.001,
            "ade20k": 0.01,
            "citys": 0.01,
            "sbu": 0.001,
            "substrate": 0.0001,
        }
        args.lr = lrs[args.dataset.lower()] / 8 * args.batch_size
    return args


class Trainer(object):
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)

        # image transform (your pipeline uses grayscale normalization)
        input_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.485], [0.229]),
            ]
        )

        # dataset and dataloader
        data_kwargs = {"transform": input_transform, "base_size": args.base_size, "crop_size": args.crop_size}
        train_dataset = get_segmentation_dataset(args.dataset, split="train", mode="train", **data_kwargs)
        val_dataset = get_segmentation_dataset(args.dataset, split="val", mode="val", **data_kwargs)

        args.iters_per_epoch = len(train_dataset) // (args.num_gpus * args.batch_size)
        args.max_iters = args.epochs * args.iters_per_epoch

        train_sampler = make_data_sampler(train_dataset, shuffle=True, distributed=args.distributed)
        train_batch_sampler = make_batch_data_sampler(train_sampler, args.batch_size, args.max_iters)
        val_sampler = make_data_sampler(val_dataset, False, args.distributed)
        val_batch_sampler = make_batch_data_sampler(val_sampler, 2)

        self.train_loader = data.DataLoader(
            dataset=train_dataset,
            batch_sampler=train_batch_sampler,
            num_workers=args.workers,
            pin_memory=True,
        )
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
            jpu=args.jpu,
            norm_layer=BatchNorm2d,
        ).to(self.device)
        print(self.model)

        # resume checkpoint if needed
        if args.resume and os.path.isfile(args.resume):
            name, ext = os.path.splitext(args.resume)
            assert ext in [".pkl", ".pth"], "Sorry only .pth and .pkl files supported."
            print(f"Resuming training, loading {args.resume}...")
            self.model.load_state_dict(torch.load(args.resume, map_location=lambda storage, loc: storage))

        # loss (kept: cross_entropy ignore_index=0)
        self.criterion = get_segmentation_loss(args.model, loss_type="cross_entropy", ignore_index=0).to(self.device)

        # optimizer: same structure as your original (pretrained + exclusive if present)
        params_list = []
        if hasattr(self.model, "pretrained"):
            params_list.append({"params": self.model.pretrained.parameters(), "lr": args.lr})
        if hasattr(self.model, "exclusive"):
            for module in self.model.exclusive:
                params_list.append({"params": getattr(self.model, module).parameters(), "lr": args.lr * 10})

        self.optimizer = torch.optim.SGD(
            params_list,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

        # lr scheduling
        self.lr_scheduler = WarmupPolyLR(
            self.optimizer,
            max_iters=args.max_iters,
            power=0.9,
            warmup_factor=args.warmup_factor,
            warmup_iters=args.warmup_iters,
            warmup_method=args.warmup_method,
        )

        if args.distributed:
            self.model = nn.parallel.DistributedDataParallel(
                self.model, device_ids=[args.local_rank], output_device=args.local_rank
            )

        self.metric = SegmentationMetric(train_dataset.num_class)
        self.best_pred = 0.0

    def train(self):
        save_to_disk = get_rank() == 0
        epochs, max_iters = self.args.epochs, self.args.max_iters
        log_per_iters = self.args.log_iter
        val_per_iters = self.args.val_epoch * self.args.iters_per_epoch
        save_per_iters = self.args.save_epoch * self.args.iters_per_epoch

        start_time = time.time()
        logger.info(f"Start training, Total Epochs: {epochs:d} = Total Iterations {max_iters:d}")

        miou_records, accuracy_records = [], []
        valid_accuracy_records, valid_miou_records = [], []
        train_acc, train_miou = [], []

        self.model.train()
        for iteration, (images, targets, _) in enumerate(self.train_loader):
            try:
                iteration = iteration + 1
                self.lr_scheduler.step()

                images = images.to(self.device)
                targets = targets.to(self.device)

                outputs = self.model(images)
                self.metric.update(outputs[0], targets)
                pixAcc, mIoU, _singleacc = self.metric.get()

                train_acc.append(pixAcc)
                train_miou.append(mIoU)

                loss_dict = self.criterion(outputs, targets)
                losses = sum(loss for loss in loss_dict.values())

                loss_dict_reduced = reduce_loss_dict(loss_dict)
                losses_reduced = sum(loss for loss in loss_dict_reduced.values())

                self.optimizer.zero_grad()
                losses.backward()
                self.optimizer.step()

                eta_seconds = ((time.time() - start_time) / iteration) * (max_iters - iteration)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))

                if iteration % log_per_iters == 0 and save_to_disk:
                    logger.info(
                        "Iters: {:d}/{:d} || Lr: {:.6f} || Loss: {:.4f} || Cost Time: {} || Estimated Time: {}".format(
                            iteration,
                            max_iters,
                            self.optimizer.param_groups[0]["lr"],
                            losses_reduced.item(),
                            str(datetime.timedelta(seconds=int(time.time() - start_time))),
                            eta_string,
                        )
                    )

                if iteration % save_per_iters == 0 and save_to_disk:
                    save_checkpoint(self.model, self.args, is_best=False)

                if not self.args.skip_val and iteration % val_per_iters == 0:
                    valid_accuracy, valid_miou = self.validation()
                    valid_accuracy_records.append(valid_accuracy)
                    valid_miou_records.append(valid_miou)

                    miou_records.append(train_miou[-1])
                    accuracy_records.append(train_acc[-1])

                    self.model.train()

            except Exception as e:
                logger.error(f"Unexpected error in iteration {iteration}: {e}")
                continue

        save_checkpoint(self.model, self.args, is_best=False)

        total_training_time = time.time() - start_time
        total_training_str = str(datetime.timedelta(seconds=total_training_time))
        logger.info(
            "Total training time: {} ({:.4f}s / it)".format(total_training_str, total_training_time / max_iters)
        )

        self._save_curves(miou_records, valid_miou_records, accuracy_records, valid_accuracy_records)

    def _save_curves(self, miou_records, valid_miou_records, accuracy_records, valid_accuracy_records):
        os.makedirs(PLOT_DIR, exist_ok=True)

        plt.figure(figsize=(6, 6))
        plt.plot(range(len(miou_records)), miou_records, label="Training mIOU", marker="o", linestyle="-")
        plt.plot(range(len(valid_miou_records)), valid_miou_records, label="Test mIOU", marker="x", linestyle="--")
        plt.xlabel("Epochs")
        plt.ylabel("mIOU")
        plt.title("mIOU over Epochs")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, MIU_PLOT_NAME), dpi=300)
        plt.close()

        plt.figure(figsize=(6, 6))
        plt.plot(range(len(accuracy_records)), accuracy_records, label="Training Accuracy", marker="o", linestyle="-")
        plt.plot(range(len(valid_accuracy_records)), valid_accuracy_records, label="Test Accuracy", marker="x", linestyle="--")
        plt.xlabel("Epochs")
        plt.ylabel("Accuracy")
        plt.title("Pixel Accuracy over Epochs")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, ACC_PLOT_NAME), dpi=300)
        plt.close()

    def validation(self):
        is_best = False
        self.metric.reset()

        valid_pix_accuracy = []
        valid_miou = []

        model = self.model.module if self.args.distributed else self.model
        torch.cuda.empty_cache()
        model.eval()

        for _i, (image, target, _filename) in enumerate(self.val_loader):
            image = image.to(self.device)
            target = target.to(self.device)
            with torch.no_grad():
                outputs = model(image)

            self.metric.update(outputs[0], target)
            pixAcc, mIoU, _singleacc = self.metric.get()
            valid_pix_accuracy.append(pixAcc)
            valid_miou.append(mIoU)

        logger.info("Validation pixAcc: {:.3f}, mIoU: {:.3f}".format(valid_pix_accuracy[-1], valid_miou[-1]))

        if valid_pix_accuracy[-1] > self.best_pred:
            is_best = True
            self.best_pred = valid_pix_accuracy[-1]

        save_checkpoint(self.model, self.args, is_best)
        synchronize()
        return valid_pix_accuracy[-1], valid_miou[-1]


def save_checkpoint(model, args, is_best=False):
    directory = os.path.expanduser(args.save_dir)
    os.makedirs(directory, exist_ok=True)

    filename = "{}_{}_{}_denseaspp_substrateshadow_train2.pth".format(args.model, args.backbone, args.dataset)
    filename = os.path.join(directory, filename)

    if args.distributed:
        model = model.module

    torch.save(model.state_dict(), filename)

    if is_best:
        best_filename = "{}_{}_{}_denseaspp_best_substrateshadow_train2.pth".format(args.model, args.backbone, args.dataset)
        best_filename = os.path.join(directory, best_filename)
        shutil.copyfile(filename, best_filename)


if __name__ == "__main__":
    args = parse_args()

    num_gpus = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
    args.num_gpus = num_gpus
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

    args.lr = args.lr * num_gpus

    logger = setup_logger(
        "semantic_segmentation",
        args.log_dir,
        get_rank(),
        filename="{}_{}_{}_pspnet_accuracy_1x1_1024x1024_shadowmodel_acc.txt".format(
            args.model, args.backbone, args.dataset
        ),
    )
    logger.info(f"Using {num_gpus} GPUs")
    logger.info(args)

    trainer = Trainer(args)
    trainer.train()
    torch.cuda.empty_cache()
