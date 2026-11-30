# Data preparation report

## Summary
```
images_total: 2823
positive_images: 1521
background_images: 1302
boxes_total: 2588
split_images:
  train: 1817
  val: 503
  test: 503
split_boxes:
  test: 345
  train: 1893
  val: 350
removed:
  blank_frame: 35
  duplicate_box: 2
  negative_subsampled_train: 820
box_fixes:
  duplicate_box: 2
box_sqrt_area_quantiles_px:
  0.05: 13.0
  0.25: 20.4
  0.5: 30.4
  0.75: 45.2
  0.95: 72.9
small_boxes_lt16px: 321
image_qc:
  ok: 3643
  blank_frame: 35

```
## Per camera
```
camera  images  positive  boxes  negative
    11     603       426    890       177
  1408     460       221    294       239
    18     355       126    147       229
   251     481       215    289       266
    26     604       407    819       197
   619     320       126    149       194
```

## Split by camera
```
        images_test  images_train  images_val  boxes_test  boxes_train  boxes_val
camera                                                                           
11               89           442          72         106          701         83
1408             73           298          89          40          188         66
18               90           174          91          19          102         26
251              90           302          89          47          208         34
26               72           443          89         109          600        110
619              89           158          73          24           94         31
```

![counts](eda/counts.png)
![boxes](eda/boxes.png)
![time](eda/time_qc.png)