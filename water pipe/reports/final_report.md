# Final report

Mode: tabular rows | model version 20261105-160509

## Comparison (test set; best model picked on validation)

```
                task               model  val_macro_f1  test_accuracy  test_macro_f1  test_weighted_f1  roc_auc_ovr  pr_auc
  fault (from joint)       Random Forest        0.9938         0.9761         0.9484            0.9772       0.9994  0.9987
section (from joint)       Random Forest        0.7406         0.7339         0.7710            0.7356       0.9362  0.8557
  fault (from joint)             XGBoost        0.9926         0.9731         0.9636            0.9748       0.9997  0.9996
section (from joint)             XGBoost        0.7380         0.7143         0.7524            0.7149       0.9215  0.8267
  fault (from joint) Deep (1D-CNN / MLP)        0.9843         0.9176         0.8986            0.9302       0.9961  0.9869
section (from joint) Deep (1D-CNN / MLP)        0.7354         0.6024         0.6209            0.5944       0.8651  0.6998
               fault       Random Forest        0.9958         0.9768         0.9699            0.9777       0.9994  0.9985
               fault             XGBoost        0.9936         0.9707         0.9609            0.9726       0.9997  0.9997
               fault Deep (1D-CNN / MLP)        0.9936         0.9370         0.8602            0.9462       0.9949  0.8788
             section       Random Forest        0.7610         0.7322         0.7726            0.7341       0.9359  0.8405
             section             XGBoost        0.7611         0.7168         0.7567            0.7183       0.9149  0.7860
             section Deep (1D-CNN / MLP)        0.7968         0.6821         0.7291            0.6784       0.8899  0.7448
               joint       Random Forest        0.5580         0.7263         0.5963            0.7413       0.9876  0.7478
               joint             XGBoost        0.5503         0.7065         0.5795            0.7208       0.9445  0.7111
               joint Deep (1D-CNN / MLP)        0.5707         0.5897         0.5047            0.6000       0.9450  0.6227
            severity       Random Forest        0.9511         0.9059         0.8428            0.9052       0.9942  0.9766
            severity             XGBoost        0.9559         0.9015         0.8304            0.9006       0.9903  0.9261
            severity Deep (1D-CNN / MLP)        0.7723         0.8881         0.8232            0.8852       0.9946  0.8785
            priority       Random Forest        0.9512         0.9086         0.9086            0.9073       0.9924  0.9842
            priority             XGBoost        0.9568         0.8705         0.8413            0.8688       0.9866  0.9740
            priority Deep (1D-CNN / MLP)        0.9728         0.9311         0.9338            0.9301       0.9961  0.9915
```

**Chosen:** fault -> Random Forest (separate), section -> Deep (1D-CNN / MLP) (separate), severity -> XGBoost, priority -> Deep (1D-CNN / MLP)

**90% target (accuracy and macro-F1 > 0.90, fault type, with thresholds):** NOT met - accuracy 0.882, macro-F1 0.798.
If not met, likely reasons: data size, class imbalance, noisy labels. Numbers are reported as measured.

## Recall vs false alarms (thresholds tuned on validation, target recall 0.9)

```
          recall  precision  false_positive_rate  threshold
leakage    0.864      0.999                0.002      0.865
blockage   0.889      1.000                0.000      0.965
damage     0.894      0.999                0.000      0.865
```
False-alarm rate on normal: 0.0

See reports/threshold_tradeoff.csv and precision_recall_curves.png.

## Learning curves


## Data problems / warnings

- ('water_pipeline_condition_dataset', 'DMA_A'): linear shift -2.1 over the period = 2.08 x std of normal data (NOT corrected; set cleaning.drift_correct: true)
- ('water_pipeline_condition_dataset', 'DMA_A'): linear shift 0.627 over the period = 1.21 x std of normal data (NOT corrected; set cleaning.drift_correct: true)
- ('water_pipeline_condition_dataset', 'DMA_B'): linear shift -2.19 over the period = 2.20 x std of normal data (NOT corrected; set cleaning.drift_correct: true)
- ('water_pipeline_condition_dataset', 'DMA_B'): linear shift 0.569 over the period = 1.09 x std of normal data (NOT corrected; set cleaning.drift_correct: true)
- ('water_pipeline_condition_dataset', 'DMA_B'): linear shift 216 over the period = 1.08 x std of normal data (NOT corrected; set cleaning.drift_correct: true)
- ('water_pipeline_condition_dataset', 'DMA_B'): linear shift 216 over the period = 1.08 x std of normal data (NOT corrected; set cleaning.drift_correct: true)
- ('water_pipeline_condition_dataset', 'DMA_C'): linear shift -2.15 over the period = 2.07 x std of normal data (NOT corrected; set cleaning.drift_correct: true)
- ('water_pipeline_condition_dataset', 'DMA_C'): linear shift 0.513 over the period = 1.07 x std of normal data (NOT corrected; set cleaning.drift_correct: true)
- ('water_pipeline_condition_dataset', 'DMA_C'): linear shift 235 over the period = 1.18 x std of normal data (NOT corrected; set cleaning.drift_correct: true)
- ('water_pipeline_condition_dataset', 'DMA_C'): linear shift 235 over the period = 1.18 x std of normal data (NOT corrected; set cleaning.drift_correct: true)

Windows purged for overlap leakage: 0