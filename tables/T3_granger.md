### Granger F-statistics (cause -> spread). n_tests=60 for Bonferroni.

| cause             |    1 |    3 |    5 |    7 |
|:------------------|-----:|-----:|-----:|-----:|
| pop_kormanyinfo   | 0    | 0.61 | 1.24 | 1.02 |
| pop_lazarinfo     | 0.13 | 0.06 | 0.19 | 0.65 |
| pop_magyar_peter  | 0.04 | 0.05 | 0.68 | 1.33 |
| pop_origo         | 0.39 | 0.84 | 0.59 | 0.6  |
| pop_telex         | 0.28 | 0.48 | 0.34 | 0.85 |
| sent_kormanyinfo  | 0.02 | 1.56 | 0.99 | 0.75 |
| sent_lazarinfo    | 0.1  | 0.03 | 0.12 | 0.31 |
| sent_magyar_peter | 0.33 | 0.8  | 0.77 | 0.58 |
| sent_origo        | 2.63 | 1.52 | 1.13 | 0.97 |
| sent_telex        | 0.05 | 0.39 | 1.2  | 1.01 |
| thr_kormanyinfo   | 0.52 | 0.35 | 3.73 | 2.76 |
| thr_lazarinfo     | 4.55 | 1.86 | 1.06 | 0.87 |
| thr_magyar_peter  | 3.28 | 1.2  | 0.91 | 0.83 |
| thr_origo         | 0.03 | 0.12 | 0.13 | 0.28 |
| thr_telex         | 4.7  | 1.89 | 1.15 | 0.96 |

### Analytic p-values

| cause             |     1 |     3 |     5 |     7 |
|:------------------|------:|------:|------:|------:|
| pop_kormanyinfo   | 0.993 | 0.61  | 0.292 | 0.421 |
| pop_lazarinfo     | 0.716 | 0.981 | 0.967 | 0.715 |
| pop_magyar_peter  | 0.848 | 0.987 | 0.637 | 0.237 |
| pop_origo         | 0.534 | 0.472 | 0.705 | 0.758 |
| pop_telex         | 0.596 | 0.698 | 0.889 | 0.55  |
| sent_kormanyinfo  | 0.901 | 0.2   | 0.423 | 0.631 |
| sent_lazarinfo    | 0.758 | 0.992 | 0.988 | 0.951 |
| sent_magyar_peter | 0.568 | 0.497 | 0.572 | 0.774 |
| sent_origo        | 0.106 | 0.209 | 0.347 | 0.455 |
| sent_telex        | 0.82  | 0.762 | 0.311 | 0.428 |
| thr_kormanyinfo   | 0.471 | 0.791 | 0.003 | 0.009 |
| thr_lazarinfo     | 0.034 | 0.137 | 0.381 | 0.53  |
| thr_magyar_peter  | 0.071 | 0.31  | 0.474 | 0.567 |
| thr_origo         | 0.861 | 0.948 | 0.985 | 0.962 |
| thr_telex         | 0.031 | 0.132 | 0.332 | 0.464 |

### Block-bootstrap p-values (block=7 days, n_boot=500)

| cause             |     1 |     3 |     5 |     7 |
|:------------------|------:|------:|------:|------:|
| pop_kormanyinfo   | 0.992 | 0.542 | 0.14  | 0.414 |
| pop_lazarinfo     | 0.688 | 0.964 | 0.844 | 0.44  |
| pop_magyar_peter  | 0.824 | 0.98  | 0.454 | 0.224 |
| pop_origo         | 0.46  | 0.422 | 0.63  | 0.692 |
| pop_telex         | 0.588 | 0.678 | 0.876 | 0.496 |
| sent_kormanyinfo  | 0.944 | 0.16  | 0.236 | 0.558 |
| sent_lazarinfo    | 0.712 | 0.99  | 0.948 | 0.808 |
| sent_magyar_peter | 0.614 | 0.44  | 0.45  | 0.67  |
| sent_origo        | 0.096 | 0.228 | 0.358 | 0.46  |
| sent_telex        | 0.804 | 0.768 | 0.324 | 0.43  |
| thr_kormanyinfo   | 0.284 | 0.552 | 0.08  | 0.118 |
| thr_lazarinfo     | 0.088 | 0.146 | 0.278 | 0.524 |
| thr_magyar_peter  | 0.068 | 0.194 | 0.298 | 0.372 |
| thr_origo         | 0.828 | 0.88  | 0.938 | 0.848 |
| thr_telex         | 0.034 | 0.128 | 0.274 | 0.386 |

### Bonferroni-adjusted analytic p-values

| cause             |   1 |   3 |     5 |     7 |
|:------------------|----:|----:|------:|------:|
| pop_kormanyinfo   |   1 |   1 | 1     | 1     |
| pop_lazarinfo     |   1 |   1 | 1     | 1     |
| pop_magyar_peter  |   1 |   1 | 1     | 1     |
| pop_origo         |   1 |   1 | 1     | 1     |
| pop_telex         |   1 |   1 | 1     | 1     |
| sent_kormanyinfo  |   1 |   1 | 1     | 1     |
| sent_lazarinfo    |   1 |   1 | 1     | 1     |
| sent_magyar_peter |   1 |   1 | 1     | 1     |
| sent_origo        |   1 |   1 | 1     | 1     |
| sent_telex        |   1 |   1 | 1     | 1     |
| thr_kormanyinfo   |   1 |   1 | 0.172 | 0.539 |
| thr_lazarinfo     |   1 |   1 | 1     | 1     |
| thr_magyar_peter  |   1 |   1 | 1     | 1     |
| thr_origo         |   1 |   1 | 1     | 1     |
| thr_telex         |   1 |   1 | 1     | 1     |