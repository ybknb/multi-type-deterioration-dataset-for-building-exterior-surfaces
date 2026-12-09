# Dataset notes

## 1 Source

- Root directory: `G:/alldate` (the `path` entry in `mydata.yaml`; change it to the local path before reproducing)
- Layout:

```
alldate/
  train/images  train/labels
  val/images    val/labels
  test/images   test/labels
```

- Classes: `crack`, `spalling`, `seepage`, `mold` (same order as in `mydata.yaml`)

## 2 Counts

| Split | Images | Label files | Unique images (MD5) | Instances |
|---|---|---|---|---|
| train | 3,709 | 4,208 | 2,970 | - |
| val | 1,052 | 1,052 | 998 | 2,020 |
| test | 24 | 24 | 23 | - |

- Of the 4,208 training label files, 499 have no matching image (orphan labels); they are ignored during training.
- 739 of the 3,709 training images are duplicate copies (identical content under a different name, or different
  content under the same name, decided by file MD5).
- 54 of the 1,052 validation images are duplicate copies.

## 3 Overlap between splits

Comparing unique images by file MD5:

- **363 images** occur in both the training and the validation split, which is **36.4%** of the unique validation
  images.
- All 23 unique test images are also contained in the validation split.

Consequently this package:

1. reports every metric on the complete validation split (1,052 images) and never uses the test split for reporting;
2. does not use the re-drawn 8:1:1 split (that split has an even larger train/validation overlap);
3. keeps the original split for training and does not re-split after de-duplication.

## 4 Verification

```bash
python check_dataset.py --root G:/alldate
```

The script prints, for each split, the number of images, the number of labels, the number of orphan labels, the number
of duplicate groups and the number of images shared with the other splits. Hashing uses the file content (MD5), not the
file name.

## 5 Known limitation

Duplicates and the train/validation overlap make the absolute metrics optimistic, in particular for the part of the
validation split that also occurs in training. A non-overlapping protocol can be obtained by removing the 363 shared
images from the validation split and re-evaluating; this package does not apply that filter and reports the complete
original validation split.
