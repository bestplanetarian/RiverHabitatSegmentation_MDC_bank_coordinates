# Underwater Substrate Segmentation (SegSP)

SegSP predicts substrate classes from grayscale sonar imagery and can refine those predictions with SNIC superpixels.

This repo now supports two practical prediction workflows:

1. Regular image-folder inference
2. Whole-orthomosaic inference on a large GeoTIFF

## What Changed

The current pipeline behavior is:

1. predict substrate classes
2. run SNIC refinement
3. run the bank-only model
4. overwrite refined foreground where bank is predicted

For whole orthomosaics:

1. split the large GeoTIFF into equal large parts
2. skip parts with no valid foreground pixels
3. predict valid parts
4. refine each predicted part at `width/4 x height/4`
5. keep the final stitched GeoTIFF at that quarter-scale resolution
6. preserve georeferencing in the stitched output

## Environment

Recommended:

* Python `3.12.x`
* `venv` + `pip`
* PyTorch installed separately

This repo does not require Conda.

## Install

Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

Install PyTorch.

CPU:

```powershell
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
```

CUDA 11.8:

```powershell
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
```

Install the remaining dependencies:

```powershell
pip install -r requirements.txt
```

Compile SNIC once:

```powershell
cd SNIC-master\SNIC-master\snic_python_interface
python compile_snic_lib.py
cd ..\..\..
```

## Inputs

Supported image extensions:

* `.png`
* `.jpg`
* `.jpeg`
* `.tif`
* `.tiff`
* `.bmp`

Typical folders:

```text
Trained_weight/
  <checkpoint>.pth

test_images/
  label_removed_images/
  label_removed_labels/

tif-files/
  <whole orthomosaic .tif files>
```

## Main Commands

### 1) Regular prediction-only inference

```powershell
python scripts\run_inference.py `
  --model deeplabv3 `
  --backbone resnet50 `
  --dataset substrate `
  --checkpoint Trained_weight\deeplabv3_resnet50_substrate_deeplabv3_best_substrateshadow_model2.pth `
  --images-dir test_images\label_removed_images `
  --pred-only
```

### 2) Whole orthomosaic inference in one command

This is the new user-facing command when:

* `--whole-mosaic` is true
* `--pred-only` is true

```powershell
python scripts\run_inference.py `
  --model deeplabv3 `
  --backbone resnet50 `
  --dataset substrate `
  --checkpoint Trained_weight\deeplabv3_resnet50_substrate_deeplabv3_best_substrateshadow_model2.pth `
  --pred-only `
  --whole-mosaic
```

Default behavior for `--pred-only --whole-mosaic`:

* looks in `tif-files/`
* picks the first `.tif` if `--orthomosaic-path` is not given
* if width and height are both greater than `10000`, split into `3 x 3`
* if only width is greater than `10000`, split into `3` horizontal parts
* if only height is greater than `10000`, split into `3` vertical parts
* ignore parts with no valid foreground pixels
* run substrate prediction on valid parts
* run SNIC refinement at quarter scale for each predicted big part
* run bank prediction after refinement
* overwrite refined foreground where bank overlaps
* stitch to a quarter-scale georeferenced orthomosaic

### 3) Whole orthomosaic with an explicit file

```powershell
python scripts\run_inference.py `
  --model deeplabv3 `
  --backbone resnet50 `
  --dataset substrate `
  --checkpoint Trained_weight\deeplabv3_resnet50_substrate_deeplabv3_best_substrateshadow_model2.pth `
  --pred-only `
  --whole-mosaic `
  --orthomosaic-path tif-files\Big_RockfordBeach_032924_EGN_shadow_3cm_rect_wcr_mosaic_0.tif
```

### 4) Evaluation mode

```powershell
python scripts\run_inference.py `
  --model deeplabv3 `
  --backbone resnet50 `
  --dataset substrate `
  --checkpoint Trained_weight\deeplabv3_resnet50_substrate_deeplabv3_best_substrateshadow_model2.pth `
  --images-dir test_images\label_removed_images `
  --labels-dir test_images\label_removed_labels
```

## Useful Options

Regular / shared options:

* `--no-cuda`
* `--bank-class-index`
* `--bank-output-index`
* `--bank-checkpoint`

Whole mosaic options:

* `--whole-mosaic`
* `--orthomosaic-path`
* `--orthomosaic-dir`
* `--max-part-dim`
* `--geotiff-python-exe`

## Output Folders

### Regular image-folder outputs

Raw predictions:

* `runs/<model>_<backbone>_substrate_predonly/`

Refined outputs:

* `superpixel_refinement/<model>_<backbone>_substrate_predonly/`

Files written there include:

* `<stem>.png`
* `<stem>_raw.png`
* `<stem>_overlay.png`

### Whole orthomosaic outputs

Working folders:

* `orthomosaic_work/<source_stem>/parts/`
* `orthomosaic_work/<source_stem>/parts_valid/`
* `orthomosaic_work/<source_stem>/parts_metadata.json`

Final stitched GeoTIFF outputs:

* `orthomosaic_outputs/<model>_<backbone>_substrate_predonly/<source_stem>_whole_mosaic_q4_bank_after_refine/`

Inside that folder:

* `<source_stem>_refined_raw.tif`
* `<source_stem>_refined_color.tif`
* `<source_stem>_refined_overlay.tif`

These stitched orthomosaic outputs are:

* quarter-scale
* georeferenced
* bank-overwritten after refinement

## Current Whole-Mosaic Example

Validated on:

* `Big_RockfordBeach_032924_EGN_shadow_3cm_rect_wcr_mosaic_0.tif`

Final validated folder:

* [orthomosaic_outputs/deeplabv3_resnet50_substrate_predonly/Big_RockfordBeach_032924_EGN_shadow_3cm_rect_wcr_mosaic_0_whole_mosaic_q4_bank_after_refine](C:\Users\zhang\OneDrive\Documents\River-substrate-segmentation-MDC\orthomosaic_outputs\deeplabv3_resnet50_substrate_predonly\Big_RockfordBeach_032924_EGN_shadow_3cm_rect_wcr_mosaic_0_whole_mosaic_q4_bank_after_refine)

## Troubleshooting

`python` or `py` not found:

* install a standard Python from python.org

`torch` not found:

* install PyTorch before `requirements.txt`

`osgeo` / GDAL not found for whole mosaics:

* pass `--geotiff-python-exe`
* or use a QGIS Python install

SNIC compile failure:

* install Visual C++ Build Tools
* rerun `python compile_snic_lib.py`

Whole-mosaic rerun fails to overwrite old `.tif` files:

* close viewers that may have the output open
* rerun after stale Python jobs are stopped

## License

See [LICENSE](LICENSE).
