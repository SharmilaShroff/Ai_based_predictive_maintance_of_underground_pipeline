# Final report
Run: 2026-11-05T17:30:20+00:00 | mode: static tabular

## Comparison (test set)
| task | model | val_macro_f1 | test_accuracy | test_macro_f1 | test_weighted_f1 | test_macro_precision | test_macro_recall | test_macro_roc_auc | test_macro_pr_auc |
|---|---|---|---|---|---|---|---|---|---|
| fault | rf | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| fault | xgb | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| fault | deep | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| leak | rf | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| leak | xgb | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| leak | deep | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| severity | rf | 0.9511 | 0.9760 | 0.9640 | 0.9760 | 0.9566 | 0.9732 | 0.9989 | 0.9908 |
| severity | xgb | 0.9607 | 0.9787 | 0.9695 | 0.9787 | 0.9663 | 0.9730 | 0.9995 | 0.9974 |
| severity | deep | 0.9539 | 0.9707 | 0.9568 | 0.9707 | 0.9479 | 0.9682 | 0.9988 | 0.9909 |
| inspection_priority | rf | 0.9819 | 0.9893 | 0.9871 | 0.9894 | 0.9867 | 0.9877 | 0.9997 | 0.9989 |
| inspection_priority | xgb | 0.9814 | 0.9800 | 0.9758 | 0.9800 | 0.9755 | 0.9763 | 0.9996 | 0.9984 |
| inspection_priority | deep | 0.9784 | 0.9814 | 0.9775 | 0.9814 | 0.9770 | 0.9784 | 0.9995 | 0.9982 |
| section | rf | 0.9294 | 0.9268 | 0.9255 | 0.9265 | 0.9258 | 0.9269 | 0.9947 | 0.9800 |
| section | xgb | 0.9321 | 0.9294 | 0.9284 | 0.9290 | 0.9285 | 0.9296 | 0.9938 | 0.9786 |
| section | deep | 0.9139 | 0.9015 | 0.9014 | 0.9018 | 0.9019 | 0.9017 | 0.9918 | 0.9680 |
| joint | rf | 0.9045 | 0.9254 | 0.8857 | 0.9250 | 0.9045 | 0.8927 | 0.9991 | 0.9733 |
| joint | xgb | 0.8978 | 0.9321 | 0.9227 | 0.9320 | 0.9261 | 0.9296 | 0.9985 | 0.9698 |
| joint | deep | 0.8556 | 0.8948 | 0.8597 | 0.8940 | 0.8624 | 0.8749 | 0.9985 | 0.9503 |

## Best model (fault task, by validation macro-F1): **rf**
Test accuracy=1.000, macro-F1=1.000. 90% target MET (honest numbers; no test tuning).

## Learning curves
Learning curves disabled.

## Recall vs false-alarm trade-off (test)
```
{'per_class': {'leakage': {'threshold': 0.9521924192162216, 'recall': 0.9591836734693877, 'precision': 1.0, 'false_positive_rate': 0.0, 'n_true': 49}, 'blockage': {'threshold': 0.8770692680104543, 'recall': 1.0, 'precision': 1.0, 'false_positive_rate': 0.0, 'n_true': 29}, 'damage': {'threshold': 0.740373644398229, 'recall': 0.9444444444444444, 'precision': 1.0, 'false_positive_rate': 0.0, 'n_true': 18}}, 'false_alarm_rate_on_normal': 0.0, 'missed_fault_rate': 0.0}
```
Thresholds were tuned on validation only; see threshold_tradeoff.csv and pr_curves.png.

## Data problems / warnings
- Section task caveat: pipe_age/diameter/wall_thickness/material are constant per section, so the section model can reach high scores by recognising these static attributes rather than the fault location. Interpret section results accordingly.
- 'source' is never used as a feature; see the source probe in data_summary.txt.

## Separate vs joint (fault_section) models
{'rf': {'fault_accuracy': 1.0, 'fault_macro_f1': 1.0, 'section_accuracy': 0.9254327563249002, 'section_macro_f1': 0.9242377685358638}, 'xgb': {'fault_accuracy': 1.0, 'fault_macro_f1': 1.0, 'section_accuracy': 0.9320905459387483, 'section_macro_f1': 0.9308892352070689}, 'deep': {'fault_accuracy': 1.0, 'fault_macro_f1': 1.0, 'section_accuracy': 0.8948069241011984, 'section_macro_f1': 0.8931856716578386}}