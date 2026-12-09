# Module integration guide

`4-1-4.yaml` uses two custom modules: `C3k2_IIA` and `MCALayer`. (`C2PSA` is a native Ultralytics 8.3+ module and
needs no modification.) Integration takes the five steps below.

This directory holds the **full-layer version used by the final model**: all eight `C3k2_IIA` blocks use
`Bottleneck_IIA`, giving 2,541,999 parameters.

## File mapping

| File here | Copy to | Classes provided |
|---|---|---|
| `IIA.py` | `ultralytics/nn/modules/IIA.py` | `AttentionWeight`, `IIA`, `Bottleneck_IIA`, `C3k`, `C3k2_IIA` |
| `MCAM31.py` | `ultralytics/nn/modules/MCAM31.py` | `StdPool`, `MCAGate`, `MCALayer`, `C3k2_MCAM` |
| `reference_unused/` | do not copy | earlier three-layer version, modified C2PSA, standalone C3k2-IIA reference; none of them is part of the final model |

The full-layer behaviour is defined in `IIA.py`:

```python
# C3k2_IIA: both the c3k=True and the c3k=False branch use Bottleneck_IIA
self.m = nn.ModuleList(
    C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck_IIA(self.c, self.c, shortcut, g)
    for _ in range(n)
)

# Bottleneck_IIA: when the IIA output width differs from the bottleneck output width, align it with a 1x1 convolution
self.cv3 = Conv(c_, c2, 1) if c_ != c2 else nn.Identity()
```

> Both `IIA.py` and `MCAM31.py` carry local copies of `Conv / Bottleneck / C2f / C3 / C3k` so that they also run
> outside Ultralytics. During integration the definitions inside these files take precedence.

## Step 1: copy the files

Place `IIA.py` and `MCAM31.py` in `ultralytics/nn/modules/`.

## Step 2: edit `ultralytics/nn/modules/__init__.py`

```python
from .IIA import C3k2_IIA
from .MCAM31 import MCALayer
```

and add `"C3k2_IIA"` and `"MCALayer"` to `__all__`.

## Step 3: edit `ultralytics/nn/tasks.py`

Add to the import block at the top:

```python
from .modules.MCAM31 import MCALayer
from .modules.IIA import C3k2_IIA
```

## Step 4: register both modules in the two frozensets of `parse_model`

```python
    base_modules = frozenset(
        {
            ...
            MCALayer,     # takes only the c2 argument
            C3k2_IIA,     # takes (c1, c2, n, c3k)
            ...
        }
    )

    repeat_modules = frozenset(
        {
            ...
            C3k2_IIA,
            ...
        }
    )
```

- `MCALayer` goes into `base_modules` only (its yaml argument is written as `[1024]`);
- `C3k2_IIA` goes into both sets (its yaml arguments are written as `[512, True]`).

## Step 5: place the yaml and the loss

1. Copy `4-1-4.yaml` into any subdirectory of `ultralytics/cfg/models/`, or load it by absolute path.
2. To reproduce the loss of the final model, put `04_Ablation_Weighted_Loss/hier_loss.py` into `ultralytics/utils/`,
   overwrite `ultralytics/utils/loss.py` with the `loss.py` from the same directory, and set `YOLO_HIER_LOSS=1` during
   training.

## Verification

```python
from ultralytics import YOLO
m = YOLO('4-1-4.yaml')
print(sum(p.numel() for p in m.model.parameters()))   # must be 2541999
print(type(m.model.model[9]).__name__)                # must be MCALayer
print(type(m.model.model[10]).__name__)               # must be C2PSA

# all eight C3k2_IIA blocks must contain Bottleneck_IIA
for i, layer in enumerate(m.model.model):
    if type(layer).__name__ == 'C3k2_IIA':
        print(i, [type(b).__name__ for b in layer.m])
```

A parameter count of 2,583,032 means that the old three-layer `IIA.py` is still in place.
