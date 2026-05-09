| model                |   n_pred |   acc |   logloss |   brier |   n_dropped_zero |
|:---------------------|---------:|------:|----------:|--------:|-----------------:|
| logit_basic          |      162 | 0.574 |     0.771 |   0.255 |               42 |
| logit_full           |      162 | 0.605 |     0.857 |   0.277 |               42 |
| logit_full_x         |      162 | 0.562 |     0.908 |   0.291 |               42 |
| xgb_basic            |      162 | 0.556 |     0.918 |   0.303 |               42 |
| xgb_full             |      162 | 0.58  |     0.859 |   0.297 |               42 |
| baseline_momentum    |      166 | 0.392 |     0.72  |   0.263 |               42 |
| baseline_mean_revert |      166 | 0.608 |     0.676 |   0.242 |               42 |
| baseline_majority    |      166 | 0.464 |     0.705 |   0.256 |               42 |
| baseline_toward_zero |      166 | 0.47  |     0.704 |   0.256 |               42 |