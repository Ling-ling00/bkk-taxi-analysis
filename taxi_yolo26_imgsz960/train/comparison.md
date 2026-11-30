# Experiment comparison (sorted by test mAP50-95)

```
experiment      imgsz960  imgsz640
imgsz                960       640
batch                 16        16
epochs               100       100
best_epoch            70        94
train_min           47.2      27.1
extra                             
val_precision     0.8105    0.7949
val_recall          0.86    0.8486
val_mAP50         0.8895    0.8894
val_mAP50-95      0.6148    0.6152
test_precision    0.8858    0.8553
test_recall       0.8322     0.858
test_mAP50        0.9122    0.9068
test_mAP50-95      0.642    0.6328
conf               0.368     0.405
test_F1@conf      0.8481    0.8559
test_countMAE     0.1789     0.161
pred_cameras          94        94
pred_taxis         29497     29853
```

## Test per camera
```
            F1@conf          mAP50-95         
experiment imgsz640 imgsz960 imgsz640 imgsz960
camera                                        
11            0.855    0.855    0.670    0.685
1408          0.638    0.658    0.363    0.411
18            0.811    0.878    0.638    0.666
251           0.929    0.929    0.677    0.705
26            0.889    0.856    0.713    0.696
619           0.913    0.894    0.509    0.571
```