                task               model  val_macro_f1  test_accuracy  test_macro_f1  test_weighted_f1  roc_auc_ovr  pr_auc
  fault (from joint)       Random Forest        0.9938         0.9761         0.9484            0.9772       0.9994  0.9987
section (from joint)       Random Forest        0.7406         0.7339         0.7710            0.7356       0.9362  0.8557
  fault (from joint)             XGBoost        0.9926         0.9731         0.9636            0.9748       0.9997  0.9996
section (from joint)             XGBoost        0.7380         0.7143         0.7524            0.7149       0.9215  0.8267
  fault (from joint) Deep (1D-CNN / MLP)        0.9525         0.8710         0.8509            0.8950       0.9804  0.8856
section (from joint) Deep (1D-CNN / MLP)        0.5634         0.3944         0.4284            0.2916       0.7121  0.5385
               fault       Random Forest        0.9958         0.9768         0.9699            0.9777       0.9994  0.9985
               fault             XGBoost        0.9936         0.9707         0.9609            0.9726       0.9997  0.9997
               fault Deep (1D-CNN / MLP)        0.9488         0.9120         0.8212            0.9263       0.9861  0.8330
             section       Random Forest        0.7610         0.7322         0.7726            0.7341       0.9359  0.8405
             section             XGBoost        0.7611         0.7168         0.7567            0.7183       0.9149  0.7860
             section Deep (1D-CNN / MLP)        0.7849         0.6762         0.7283            0.6704       0.8970  0.7531
               joint       Random Forest        0.5580         0.7263         0.5963            0.7413       0.9876  0.7478
               joint             XGBoost        0.5503         0.7065         0.5795            0.7208       0.9445  0.7111
               joint Deep (1D-CNN / MLP)        0.4563         0.3864         0.4247            0.3147       0.9403  0.5660
            severity       Random Forest        0.9511         0.9059         0.8428            0.9052       0.9942  0.9766
            severity             XGBoost        0.9559         0.9015         0.8304            0.9006       0.9903  0.9261
            severity Deep (1D-CNN / MLP)        0.7403         0.8617         0.7812            0.8616       0.9829  0.8442
            priority       Random Forest        0.9512         0.9086         0.9086            0.9073       0.9924  0.9842
            priority             XGBoost        0.9568         0.8705         0.8413            0.8688       0.9866  0.9740
            priority Deep (1D-CNN / MLP)        0.9719         0.9240         0.9179            0.9227       0.9947  0.9890