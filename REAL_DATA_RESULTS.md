# Results on real public datasets

Made by `python tests/test_real_data.py`. Scores are from test rows the cleaning did not learn from.

## Tables

Each dataset had 5% copied rows, 5% gaps, wild values, an ID, a constant column and a copy of the answer planted in it.

| Dataset | Rows × columns (original) | Score type | Original data (5-fold) | After planting problems and cleaning | Combined 3 models | Test rows | Seconds |
|---|---|---|---|---|---|---|---|
| diabetes | 442 × 11 | R² | 0.420 | 0.454 | 0.483 | 89 | 1 |
| breast_cancer | 569 × 31 | accuracy | 0.958 | 0.956 | 0.956 | 114 | 3 |
| wine | 178 × 14 | accuracy | 0.983 | 1.000 | 1.000 | 36 | 2 |
| iris | 150 × 5 | accuracy | 0.940 | 0.967 | 0.967 | 30 | 2 |
| digits_table | 1797 × 65 | accuracy | 0.977 | 0.964 | 0.972 | 360 | 7 |

## Images

| Dataset | Files | Planted bad files | Removed | Classes | Accuracy on test files | Guessing | Seconds |
|---|---|---|---|---|---|---|---|
| texture_photos | 196 | 4 | 4 | 3 | 1.000 | 0.333 | 4 |
| handwritten_digits | 1797 | 0 | 0 | 10 | 0.978 | 0.103 | 11 |

## What these results do not show

- These are small, well-known teaching datasets. Your own data can behave differently.
- Each score comes from one split, so small differences (also a score above the original) are chance.
- Audio and video were tested only on generated sounds and clips, not real recordings.
