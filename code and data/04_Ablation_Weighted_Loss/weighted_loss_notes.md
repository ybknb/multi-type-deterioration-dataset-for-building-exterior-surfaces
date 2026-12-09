# Hierarchically weighted Focal-CIoU (the loss of the final model)

This directory holds the loss actually used by the final model: `wf = (1 - exp(-L_CIoU))^2`, large-object weight 0.7,
and the quality weight `Si`. The earlier English-draft variant (`L^2`, weight 0.4, no `Si`) gave a negative result and
is superseded; the old files are kept in `reference_unused/`.

## 1 Definition

For every foreground box k:

```
L_box = (1/N) * sum_k  wf(k) * ws(k) * wc(k) * Si(k) * L_CIoU(k)
wf = (1 - exp(-L_CIoU))^2
```

- `ws`: 1.6 when the target area is below 32^2, 1.0 between 32^2 and 96^2, **0.7** above 96^2
- `wc`: 1.8 for crack, 0.6 for spalling, 1.0 for seepage, 1.5 for mold; the code receives
  `{0: 1.8, 1: 0.6, 2: 1.0, 3: 1.5}` in the dataset order crack/spalling/seepage/mold
- `Si`: the alignment score taken from the assignment stage, `target_scores.max(-1)`; the paper gives only the symbol,
  so this is the closest implementable definition
- The classification loss and the DFL term are left untouched; only the CIoU regression term of `BboxLoss` is replaced

Differences from the earlier English-draft variant: `wf` changes from `L^2` to `(1 - exp(-L))^2`, the large-object
weight changes from 0.4 to 0.7, and `Si` is added. These three changes are the main reason the negative result
disappears.

## 2 How to enable it

- Put `hier_loss.py` into `ultralytics/utils/`
- Overwrite `ultralytics/utils/loss.py` with the `loss.py` from this directory
- Set `YOLO_HIER_LOSS=1` during training; when it is not set the behaviour is exactly the native YOLO loss
- The switch lives inside `BboxLoss`; `loss.py` is a complete file and differs from the official 8.3.80 release only in
  `_get_hier_loss()` and in the `BboxLoss` branch

## 3 Training settings

Identical to the structural group; only the loss differs:

```
epochs 300, imgsz 640, batch 16, SGD, lr0 0.01, lrf 0.01,
momentum 0.937, weight_decay 5e-4, mosaic 0.0, close_mosaic 10,
seed 42, deterministic True, pretrained False, amp True, workers 0
```

## 4 Results

Same validation split (1,052 images), default protocol (conf 0.001, NMS IoU 0.7):

| Configuration | Best epoch | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| Baseline YOLOv11n | - | 0.8582 | 0.8191 | 0.8507 | 0.6549 |
| Structural group (full-layer IIA, no loss) | 271 | 0.8730 | 0.8001 | 0.8558 | 0.6562 |
| **Final model (full-layer IIA + weighted loss)** | **251** | **0.8504** | **0.8223** | **0.8573** | **0.6588** |
| Earlier English-draft variant (superseded) | 272 | 0.8510 | 0.8180 | 0.8550 | 0.6466 |

- Relative to the structural group: +0.15 mAP@0.5 and +0.26 mAP@0.5:0.95, a small positive gain
- Relative to the baseline: +0.66 mAP@0.5 and +0.39 mAP@0.5:0.95
- The price is lower precision (0.8730 to 0.8504) and higher recall (0.8001 to 0.8223), that is precision traded for
  recall
- A gain of 0.15 mAP@0.5 is close to single-seed variability (about +-0.3), so it is not claimed to be significant; the
  defensible statement is that on this dataset and implementation the loss does no harm and helps slightly

## 5 Difference from the paper

The final model of the paper reports 87.93 / 66.61, this model reports 85.73 / 65.88:

- mAP@0.5 is 2.20 lower and mAP@0.5:0.95 is 0.73 lower
- the data split (3,709/1,052/24 against 4,208/526/526), the augmentation (mosaic 0 against 1.0) and the
  implementation of `Si` all differ
- this is therefore a reproduction with the method aligned but the data and augmentation not fully aligned, not a
  reproduction of the paper's exact configuration

## 6 Reproduction

1. Put `hier_loss.py` into `ultralytics/utils/` and overwrite `ultralytics/utils/loss.py` with the `loss.py` here.
2. Train with `03_Training_and_Evaluation/train_final.py`:

```bat
set YOLO_HIER_LOSS=1
python ..\03_Training_and_Evaluation\train_final.py --yaml ..\01_Model_and_Results\4-1-4.yaml --data ..\05_Data\mydata.yaml --project runs --name final --loss 1
```

3. Evaluate the trained weights with the default validation protocol.

## 7 Files

| File | Description |
|---|---|
| `hier_loss.py` | implementation of the hierarchically weighted Focal-CIoU loss |
| `loss.py` | complete patched `ultralytics/utils/loss.py`, enabled by `YOLO_HIER_LOSS=1` |
| `Results/best.pt` | final weights (identical to `01_Model_and_Results/best.pt`) |
| `Results/results.csv`, `args.yaml`, curves, confusion matrix | complete training record |
| `Results/metrics.txt` | overall and per-class metrics |
| `reference_unused/` | superseded loss variants |
