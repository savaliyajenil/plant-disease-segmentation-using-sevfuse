# Plant disease segmentation using SevFuse

This directory contains the training implementation and run metadata for the SevFuse system reported in the accompanying paper. The public code reproduces the segmentation system; the auxiliary mask-derived ordinal branch participates in training but is not presented as a validated severity-grading result.

## Reported comparison

The latest completed SegNeXt run is the 3 December 2026 run (`segnext_weighted_bnupdate_200`): 26.82% 10-class test mIoU. The latest completed SevFuse run is the 4–5 December 2026 run (`Final_test_report_Sevfuse_system200`): 41.04% test mIoU. The 44.19% SegNeXt result is from an earlier 21 November run with a different training setup: full encoder fine-tuning from iteration 1 with AdamW, followed by BatchNorm recalibration. The later comparison run used SGD, layerwise encoder learning-rate scaling, and updated BatchNorm running statistics during training. The earlier result must be disclosed and its exclusion from the primary comparison justified; it must not be omitted or described as if no higher earlier result existed. The shared test split had been inspected in earlier experiments, so this comparison is exploratory rather than a fresh confirmatory estimate.

The split manifest, class map, exclusion ledger, and a reproducible integrity-audit script are included under `data_manifest/` and `scripts/`. The audit summary in `reproducibility/` records checks against the local image/mask files. Final-run training logs, epoch-level CSV histories, test metrics, and configuration records are included under `reproducibility/`. Checkpoints and image/mask data are intentionally excluded. The repository uses MIT for the project code; third-party attribution and license terms are recorded in `THIRD_PARTY_NOTICES.md`.

## Dependencies and data

Use Python 3.10 and the package versions listed in `requirements-observed.txt` as an environment reference. The training run did not preserve a complete package freeze; those versions are the current local environment snapshot, not a cryptographic proof of the exact historical environment. `mmseg` is imported from the [official SegNeXt source tree](https://github.com/Visual-Attention-Network/SegNeXt) and MMCV must be compatible with the selected PyTorch/CUDA installation. The exact SegNeXt source commit used in the historical run was not logged.

Place the deduplicated 10-class `Dataset_final` split in `img_dir/{train,val,test}` and `ann_dir/{train,val,test}`, and place the MSCAN-L pretrained checkpoint at `SegNeXt/pretrained/mscan_l.pth`. Follow the dataset licenses; this repository does not redistribute PlantSeg, Roboflow images/masks, or model weights.

Expected project layout:

```text
project-root/
  SegNeXt/                 # SegNeXt source; includes mmseg/
    data/Dataset_final/    # train, val, test splits
    pretrained/mscan_l.pth
  src/models/sevfuse_model.py
  src/models/lovasz_loss.py
  sevfuse_release/
```

Verify image/mask existence, RGB hashes, perceptual hashes, and cross-split duplicates with `python .\sevfuse_release\scripts\verify_dataset_manifest.py --dataset-root <path-to-Dataset_final>`. The committed audit is specific to the dataset files inspected here.

You may override paths using `SEVFUSE_PROJECT_ROOT`, `SEVFUSE_DATA_ROOT`, `SEVFUSE_RESULTS_ROOT`, `SEGNEXT_ROOT`, and `MSCAN_CHECKPOINT`.

## Training

From the project root in PowerShell:

```powershell
$env:SEVFUSE_PROJECT_ROOT = (Get-Location).Path
$env:SEVFUSE_DATA_ROOT = Join-Path $env:SEVFUSE_PROJECT_ROOT 'SegNeXt/data/Dataset_final'
$env:SEVFUSE_RESULTS_ROOT = Join-Path $env:SEVFUSE_PROJECT_ROOT 'results'
$env:SEGNEXT_ROOT = Join-Path $env:SEVFUSE_PROJECT_ROOT 'SegNeXt'
$env:MSCAN_CHECKPOINT = Join-Path $env:SEGNEXT_ROOT 'pretrained/mscan_l.pth'
python .\sevfuse_release\train_sevfuse.py --epochs 200 --batch_size 2 --workers 4 --seed 42 --patience 35 --sampler_power 1 --class_weight_strength 0 --run_name Final_test_report_Sevfuse_system200
```

The run uses a class-aware weighted image sampler, shared SegNeXt-style augmentation and evaluation preprocessing, ImageNet RGB normalization, AdamW, float32 training, a lightweight FiLM-FPN decoder, auxiliary segmentation/boundary terms, and validation-mIoU checkpoint selection. The test set is evaluated after selection. Training logs, CSV history, plots, run configuration, and checkpoints are written beneath the selected results directory. This release always performs the final test evaluation after validation-based checkpoint selection. Use a new run name for a new run; do not overwrite an existing checkpoint directory.

## Provenance

The training log does not contain the executed script's hash. `reproducibility/source_provenance.json` records the candidate pre-run script snapshot and explains the limits of that attribution. The released script uses portable path configuration and points its comparison plot to the later SegNeXt run; these release adjustments do not alter the reported historical metrics. The repository does not yet grant a software license; public availability is for inspection and reproducibility review, not an explicit reuse permission.
