# Underwater Substrate Segmentation (SegSP)

Semantic segmentation pipeline for side-scan sonar substrate mapping, with optional SNIC superpixel refinement.

## Features

- Prediction + evaluation
- Prediction-only mode
- Automatic superpixel refinement after inference
- Path-configurable input folders (`--images-dir`, `--labels-dir`)
- Multiple model support: `fcn8s`, `fcn32s`, `deeplabv3`, `psp`, `denseaspp`

## Repository Notes

This repository intentionally does **not** include large runtime assets:

- model weights (`Trained_weight/`, `weights/`)
- test images and labels (`test_images/`)
- generated outputs (`runs/`, `superpixel_refinement/`, logs)

Those paths are ignored by `.gitignore`.

## Installation

```bash
pip install -r requirements.txt
pip install ninja tqdm
```

Compile SNIC once:

```bash
cd SNIC-master/SNIC-master/snic_python_interface
python compile_snic_lib.py
cd ../../..
```

## Usage

Run from repository root.

### 1) Inference + evaluation + refinement

```bash
python scripts/run_inference.py \
  --model deeplabv3 \
  --backbone resnet50 \
  --dataset substrate \
  --checkpoint Trained_weight/deeplabv3_resnet50_substrate_deeplabv3_best_substrateshadow_model2.pth \
  --images-dir test_images/label_removed_images \
  --labels-dir test_images/label_removed_labels
```

### 2) Prediction-only + refinement

```bash
python scripts/run_inference.py \
  --model deeplabv3 \
  --backbone resnet50 \
  --dataset substrate \
  --checkpoint Trained_weight/deeplabv3_resnet50_substrate_deeplabv3_best_substrateshadow_model2.pth \
  --images-dir /path/to/your/images \
  --pred-only
```

## Outputs

- Eval mode predictions: `runs/<model>_<backbone>_substrate/`
- Pred-only predictions: `runs/<model>_<backbone>_substrate_predonly/`
- Eval refinement: `superpixel_refinement/<model>_<backbone>_substrate/`
- Pred-only refinement: `superpixel_refinement/<model>_<backbone>_substrate_predonly/`
- Confusion matrices: `confusion_matrix/` (eval mode)

## CLI Help

```bash
python scripts/run_inference.py --help
```

## License

See [LICENSE](LICENSE).
