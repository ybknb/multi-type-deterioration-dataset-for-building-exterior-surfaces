# Full-layer IIA with the hierarchically weighted loss (code and staged results)

This directory is the **latest code** inside the `reviewer materials` package and follows the method of the Chinese
paper "Multi-type deterioration characterisation of building interior surfaces based on machine vision":

- Structure: all eight `C3k2` blocks contain IIA (no longer three layers only), with `MCALayer` and the native `C2PSA`
  retained
- Loss: hierarchically weighted Focal-CIoU, `wf = (1 - exp(-L_CIoU))^2`, large-object weight 0.7, quality weight `Si`

`02_Model_Code` and `04_Ablation_Weighted_Loss` hold the final deliverable version. **Training is complete and `01`-`04`
have been synchronised with the final model; this directory is kept as the training-stage record.** Where the two
disagree, `01`-`04` govern.

## Differences from the earlier version

| Item | Earlier version (02/04) | This directory |
|---|---|---|
| IIA coverage | 3 of the 8 C3k2 blocks (layers 6/8/22) | all 8 (layers 2/4/6/8/13/16/19/22) |
| Parameters | 2,583,032 | **2,541,999** |
| Focal term | `L_CIoU^2` | `(1 - exp(-L_CIoU))^2` |
| Large-object weight (>96^2) | 0.4 | **0.7** |
| Quality weight `Si` | not implemented | alignment score of the assignment stage, `target_scores.max(-1)` |
| Class weights | `[1.8, 0.6, 1.0, 1.5]` (crack/spalling/seepage/mold) | same semantics: crack 1.8, spalling 0.6, seepage 1.0, mold 1.5 |
| Data / mosaic | G: 3,709/1,052/24, mosaic 0 | identical |

Note: `Bottleneck_IIA` adds a 1x1 projection `cv3` when `c_ != c2`, to map the IIA output width back to the output
width of the original bottleneck. This is an implementation detail required by the full-layer connection that the paper
does not describe separately.

## File list

| File | Description |
|---|---|
| `IIA.py` | full-layer IIA; the `c3k=False` branch of `C3k2_IIA` also uses `Bottleneck_IIA` |
| `MCAM31.py` | `MCALayer` / `MCAGate`, unchanged |
| `hier_loss.py` | hierarchically weighted Focal-CIoU with `quality` (`Si`) support |
| `loss.py` | complete patched `ultralytics/utils/loss.py`; the loss above is enabled by `YOLO_HIER_LOSS=1` |
| `train_chinese_full.py` | the training script actually used, containing both run configurations |
| `eval_chinese_full.py` | evaluation script using the default validation protocol |
| `4-1-4.yaml` | network structure, unchanged |
| `mydata.yaml` | dataset configuration; the `path` entry must be edited before use |
| `args_struct.yaml` | training settings of the structural group (actual values) |
| `results_struct.csv` | complete 300-epoch log of the structural group |
| `struct_best.pt` | best weights of the structural group (epoch 271) |
| `struct_curves/` | PR/F1/P/R curves, confusion matrix, results.png |
| `struct_metrics.txt` | overall metrics of the structural group |
| `args_loss.yaml` | training settings of the final group |
| `results_loss.csv` | complete 300-epoch log of the final group |
| `stubs/pytorch_wavelets.py` | stub module required by the custom branch that imports RHDWT |
| `requirements.txt` | Python / torch / ultralytics versions |

## How to use

1. **Back up** `ultralytics/utils/loss.py` and overwrite it with the `loss.py` from this directory. It is a complete
   file, not a diff.
2. Copy `IIA.py` and `MCAM31.py` into `ultralytics/nn/modules/` and register them in `modules/__init__.py` and
   `tasks.py` following `02_Model_Code/integration_guide.md`.
3. Copy `hier_loss.py` into `ultralytics/utils/`.
4. Edit the three paths `YAML`, `DATA` and `PROJECT` at the top of `train_chinese_full.py`, together with the custom
   ultralytics root in `sys.path`.
5. Run:
   - structural group (no weighted loss): `python train_chinese_full.py --run struct`
   - final group (structure + weighted loss): `python train_chinese_full.py --run loss`

The script sets `YOLO_HIER_LOSS=1/0` automatically; when a single group is run by hand the variable must also be set
explicitly, otherwise training falls back to the native CIoU loss.

Evaluation:

```bash
python eval_chinese_full.py --weights struct_best.pt --data mydata.yaml
```

## Current results

Structural group (full-layer IIA, no weighted loss, 300 epochs, 5.62 h):

| Metric | Best (epoch 271) | Last epoch (300) |
|---|---|---|
| P | 0.8730 | - |
| R | 0.8001 | - |
| mAP@0.5 | **0.8558** | 0.8553 |
| mAP@0.5:0.95 | **0.6562** | 0.6534 |

Same-protocol comparison:

| Model | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|
| Baseline YOLOv11n | 85.07 | 65.49 |
| seed42 (three layers with IIA) | 85.50 | 66.25 |
| **Full-layer IIA (structural group here)** | **85.58** | **65.62** |
| Chinese paper, "complete structural improvement" | 87.06 | 65.72 |

Final group (structure + weighted loss, 300 epochs, about 6 h):

| Metric | Value |
|---|---|
| Best epoch | 251 |
| P | 0.8504 |
| R | 0.8223 |
| mAP@0.5 | **0.8573** |
| mAP@0.5:0.95 | **0.6588** |

Same-protocol comparison:

| Model | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|
| Baseline YOLOv11n | 85.07 | 65.49 |
| seed42 (three layers with IIA) | 85.50 | 66.25 |
| Structural group (full-layer, no loss) | 85.58 | 65.62 |
| **Final group (full-layer + weighted loss)** | **85.73** | **65.88** |
| Chinese paper, "final model" | 87.93 | 66.61 |

The final weights and curves have been merged into `01_Model_and_Results`; `results_loss.csv` here is the complete
300-epoch log.

## Protocol and limitations

- The data are still the 3,709 / 1,052 / 24 split of `G:\alldate` (4,785 images in total), not the 5,260 images and
  4,208 / 526 / 526 split of the Chinese paper.
- `mosaic = 0` here, 1.0 in the paper; rotation, vertical flip and 10% Gaussian noise are not enabled.
- The absolute metrics here **cannot be compared directly with the paper**; they serve the structural and loss
  ablation under one protocol.
- The paper gives only the symbol `Si` and the phrase "target quality weight obtained during the assignment stage",
  without a formula; this implementation uses the maximum alignment score of the assigner, which is the closest
  implementable definition.
- A comment in `loss.py` still mentions the old threshold `962^2`; the effective threshold is `96^2`, as implemented in
  `get_scale_weight` of `hier_loss.py`.
- The difference between 2,541,999 parameters here and 2.58 M in the paper comes from the full-layer connection and the
  1x1 projection; the paper does not give enough detail to reproduce its exact parameter count.

## Status

- [x] Structural group: 300 epochs completed
- [x] Final group: 300 epochs completed
- [x] `best.pt`, curves and metrics merged into `01_Model_and_Results`, and the package README updated
