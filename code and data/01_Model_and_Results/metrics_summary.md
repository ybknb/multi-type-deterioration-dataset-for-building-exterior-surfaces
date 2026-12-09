# Final model: metrics summary

## 1 Model

| Item | Value |
|---|---|
| Structure | `4-1-4.yaml`: all eight `C3k2` blocks contain IIA; layer 9 is `MCALayer`; layer 10 is the native `C2PSA`; the three detection heads are unchanged |
| Parameters | 2,541,999 (2.54 M) |
| Weights | `best.pt`, epoch 251, SHA256 `41FD8CAA9F7F4A2DDAF074F0C1911EB6EAB9A3AD2EE77D1A69D14B13A9CBD504` |
| Classes | crack, spalling, seepage, mold |
| Training | from scratch, seed 42, 300 epochs, batch 16, SGD, mosaic 0, close_mosaic 10 |
| Loss | hierarchically weighted Focal-CIoU: `wf = (1 - exp(-L_CIoU))^2`, large-object weight 0.7, quality weight `Si` |

## 2 Validation setting

- Data: the validation split of `mydata.yaml`, 1,052 images, 2,020 instances
- imgsz 640, batch 16
- conf 0.001, NMS IoU 0.7 (Ultralytics defaults)
- no test-time augmentation and no post-hoc tuning

## 3 Overall metrics

| P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| 0.8504 | 0.8223 | 0.8573 | 0.6588 |

Epoch 251 in `results.csv` records 0.8572 / 0.6595; the table above is an independent re-computation from `best.pt`,
and the difference lies within validation noise.

## 4 Per-class metrics

| Class | Instances | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| crack | 783 | 0.7196 | 0.4512 |
| spalling | 803 | 0.8885 | 0.6829 |
| seepage | 130 | 0.9946 | 0.9532 |
| mold | 304 | 0.8264 | 0.5479 |

## 5 Comparison on the same protocol

| Model | Structure | Loss | Parameters | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| Baseline YOLOv11n | original | native | 2,590,620 | 85.07 | 65.49 |
| seed42 (previous version) | 3/8 layers with IIA | native | 2,583,032 | 85.50 | 66.25 |
| Structural group | 8/8 layers with IIA | native | 2,541,999 | 85.58 | 65.62 |
| **Final model** | **8/8 layers with IIA** | **weighted loss** | **2,541,999** | **85.73** | **65.88** |
| Chinese paper, "complete structure" | 8/8 layers with IIA | native | 2.58 M | 87.06 | 65.72 |
| Chinese paper, "final model" | 8/8 layers with IIA | weighted loss | 2.58 M | 87.93 | 66.61 |

Relative to the structural group the weighted loss adds 0.15 mAP@0.5 and 0.26 mAP@0.5:0.95, so on this dataset the
loss is a small positive gain. Relative to the previous seed42 version, mAP@0.5 is 0.23 higher while mAP@0.5:0.95 is
0.37 lower.

## 6 Difference from the paper

- mAP@0.5: 85.73 against 87.93, that is **2.20** lower
- mAP@0.5:0.95: 65.88 against 66.61, that is **0.73** lower
- Parameters: 2,541,999 against 2.58 M, about 0.6% lower

The main differences in setting are:

1. Data: the local `G:\alldate` split is 3,709 / 1,052 / 24 (4,785 images), whereas the paper uses 5,260 images with a
   4,208 / 526 / 526 split.
2. Augmentation: `mosaic=0` here against `mosaic=1.0` in the paper; rotation of +-15 degrees, vertical flip and 10%
   Gaussian noise are not enabled.
3. `Si`: the paper gives only the symbol and no formula; this implementation uses the assigner alignment score,
   `target_scores.max(-1)`.
4. Hardware: RTX 5060 Laptop with 8 GB here, RTX 4090 in the paper; this does not affect accuracy but changes the
   training time.

Absolute values therefore cannot be compared directly with the paper. What this package does provide is a complete,
re-computable structural and loss ablation on one dataset under one protocol.

## 7 Epoch selection

`best.pt` is chosen by fitness = 0.1 x mAP@0.5 + 0.9 x mAP@0.5:0.95:

- epoch 251: mAP@0.5 0.8572, mAP@0.5:0.95 0.6595, fitness 0.6793
- 300 epochs are recorded in `results.csv`

## 8 Re-computation

```bash
python ../03_Training_and_Evaluation/eval_final.py --weights best.pt --data ../05_Data/mydata.yaml
```

A single-GPU re-computation should agree with the table to within +-0.3. A larger difference usually means that the
`path` in `mydata.yaml`, the class order or the ultralytics version is wrong; see Section 4 of the package README.
