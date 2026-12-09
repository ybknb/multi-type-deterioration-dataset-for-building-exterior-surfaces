# Reviewer materials: full-layer IIA with the Chinese-paper weighted loss (final model)

This package corresponds to the final model of the paper, **4-1-4 (C3k2-IIA + MCALayer + C2PSA + hierarchically
weighted Focal-CIoU)**, trained from scratch with seed 42.

- Structure: all eight `C3k2` blocks contain IIA, layer 9 is `MCALayer`, layer 10 is the native `C2PSA`
- Parameters: 2,541,999 (2.54 M)
- Input: 640x640, four classes: crack, spalling, seepage, mold
- Training protocol: 300 epochs, batch 16, SGD, lr0 0.01, lrf 0.01, momentum 0.937, weight decay 5e-4,
  patience 50, mosaic 0, close_mosaic 10, pretrained False, seed 42, deterministic True
- Loss: hierarchically weighted Focal-CIoU, `wf = (1 - exp(-L_CIoU))^2`, large-object weight 0.7, quality weight `Si`

## 1 Metrics (default validation protocol: conf = 0.001, NMS IoU = 0.7)

Validation split: 1,052 images, 2,020 instances.

| P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| 0.8504 | 0.8223 | **0.8573** | **0.6588** |

| Class | Instances | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| crack | 783 | 0.7196 | 0.4512 |
| spalling | 803 | 0.8885 | 0.6829 |
| seepage | 130 | 0.9946 | 0.9532 |
| mold | 304 | 0.8264 | 0.5479 |

`best.pt` corresponds to epoch 251, selected by fitness = 0.1 x mAP@0.5 + 0.9 x mAP@0.5:0.95; `results.csv` holds
the complete 300-epoch record.

## 2 Directories

| Directory | Contents |
|---|---|
| `01_Model_and_Results` | best.pt, network yaml, args.yaml, results.csv, training curves, confusion matrix, `metrics_detail.txt`, `metrics_summary.md` |
| `02_Model_Code` | Full-layer IIA / MCAM sources and the five-step ultralytics registration guide; unused implementations are kept in `reference_unused/` |
| `03_Training_and_Evaluation` | `train_final.py`, `eval_final.py`, `check_env.py`, one-click bat files, requirements, wavelets stub |
| `04_Ablation_Weighted_Loss` | Implementation of the weighted loss, final weights and results, and the structural-group reference |
| `05_Data` | Dataset configuration, dataset statistics and verification script |
| `06_Segmentation_and_Measurement` | U-Net training and evaluation, QR calibration, mask post-processing, crack measurement |
| `07_Detection_Inference` | Single-image and batch detection scripts, FastAPI service entry point |
| `08_Full_IIA_Chinese_Loss` | Training-stage copy of the code and results, already merged into `01`-`04` and kept for traceability |

## 3 Three-step verification

```bash
# 1) structure check: should report 2,541,999 parameters, layer 9 = MCALayer, layer 10 = C2PSA,
#    and eight C3k2_IIA blocks, all containing IIA
python 03_Training_and_Evaluation/check_env.py --yaml 01_Model_and_Results/4-1-4.yaml

# 2) metric re-computation: should return 0.8504 / 0.8223 / 0.8573 / 0.6588
python 03_Training_and_Evaluation/eval_final.py --weights 01_Model_and_Results/best.pt --data 05_Data/mydata.yaml

# 3) training from scratch (optional, 300 epochs)
python 03_Training_and_Evaluation/train_final.py --yaml 01_Model_and_Results/4-1-4.yaml \
    --data 05_Data/mydata.yaml --project runs --name final --loss 1
```

Before training or evaluating, register `C3k2_IIA` and `MCALayer` following
`02_Model_Code/integration_guide.md`; with `--loss 1` also install `hier_loss.py` and `loss.py` following
`04_Ablation_Weighted_Loss/weighted_loss_notes.md`. The `path` entry in `05_Data/mydata.yaml` must be pointed at the
local copy of the dataset.

## 4 Environment

Python 3.13.7, torch 2.7.1+cu128, torchvision 0.22.1+cu128, numpy 2.5.5, ultralytics 8.3.80 with the custom modules
registered. RTX 50-series cards require the cu128 build.

**Evaluation must be run with ultralytics 8.3.80.** Later releases compute average precision differently and return
about 83.08 mAP@0.5 for the same weights, instead of 85.73.

A full 300-epoch run takes about 5.6 h on an RTX 5060 Laptop (5.62 h for the structural group, about 6 h for the final
group).

## 5 Ablation results

All rows were produced on the same data split under the same training protocol.

| Configuration | Structure | Loss | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| Baseline YOLOv11n | original | native | 0.8507 | 0.6549 |
| seed42 (previous version) | 3/8 layers with IIA | native | 0.8550 | 0.6625 |
| Structural group | 8/8 layers with IIA | native | 0.8558 | 0.6562 |
| **Final model** | **8/8 layers with IIA** | **weighted loss** | **0.8573** | **0.6588** |
| Chinese paper, "complete structure" | 8/8 layers with IIA | native | 0.8706 | 0.6572 |
| Chinese paper, "final model" | 8/8 layers with IIA | weighted loss | 0.8793 | 0.6661 |

- Relative to the structural group, the weighted loss adds +0.15 mAP@0.5 and +0.26 mAP@0.5:0.95; the size of this gain
  is close to single-seed variability, so no significance is claimed.
- Relative to the baseline, the final model adds +0.66 mAP@0.5 and +0.39 mAP@0.5:0.95.
- Relative to the final model of the paper, mAP@0.5 is 2.20 lower and mAP@0.5:0.95 is 0.73 lower.

## 6 Dataset notes

- Original split: 3,709 training / 1,052 validation / 24 test images.
- Four classes: crack, spalling, seepage, mold.
- The training split contains 739 duplicate copies (2,970 unique images); the validation split contains 54 duplicate
  copies (998 unique images).
- 363 unique images occur in both the training and the validation split, which is 36.4% of the unique validation
  images.
- All 23 unique test images are also contained in the validation split, and the sample is too small to support
  statistical conclusions. Every metric in this package is therefore reported on the validation split; the test split
  is not used for reporting.

The detailed counting method is given in `05_Data/data_notes.md` and can be re-checked with
`05_Data/check_dataset.py`.

## 7 Notes

1. Every metric in this package is a measured value of the `best.pt` above on the 1,052-image validation split, with no
   selection and no post-hoc tuning.
2. The `iou` argument of `model.val(iou=...)` is the NMS threshold, not the AP matching threshold; the Ultralytics
   default of 0.7 is used throughout.
3. Mosaic augmentation is disabled for the final model (`mosaic=0`).
4. The weighted loss is controlled by the separate switch `YOLO_HIER_LOSS=1`; with `--loss 0` the training behaviour is
   identical to native YOLO, which is what the structural ablation uses.
5. The paper gives no explicit formula for `Si`; this implementation takes the alignment score of the assigner,
   `target_scores.max(-1)`.
6. `01`-`04` are the final deliverable; `09` is the training-stage copy. Where the two disagree, `01`-`04` govern.
