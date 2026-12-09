# CMPE 401 — Instructor-Defined Project 1
## Object Detection and Optimization Using YOLOv11

**Author:** Emma Hendry  
**Course:** CMPE 401  
**Dataset:** VisDrone2019-DET

## 1. Project Overview

The goal of this project was to develop and improve a YOLOv11 object detection model using the VisDrone dataset. The dataset contains images with objects of varying sizes and densities.

I started by fine-tuning a pretrained YOLO11n model to establish a baseline. I then performed a series of experiments to see how changing the model and training parameters affected detection accuracy, training time, and the training and validation loss curves. Model performance was evaluated using precision, recall, mAP@50, and mAP@50–95.

## 2. Dataset

The VisDrone dataset consists of images captured by drones and includes 10 object detection classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, and motor.

| Dataset split | Number of images | Purpose |
| --- | ---: | --- |
| Training | 6,471 | Model training |
| Validation | 548 | Monitoring generalization and selecting models |
| Test | TBD | Reserved for independent model evaluation |

## 3. Model Architecture

I chose YOLO11n, the nano version of YOLOv11, as my baseline model and initialized it with pretrained weights (`yolo11n.pt`). I chose the nano model because it is smaller and requires less time to train.

| Component | Purpose |
| --- | --- |
| Backbone | Extracts features from the input image |
| Neck | Combines features from different spatial scales |
| Detection head | Predicts bounding boxes and object classes at multiple scales |

## 4. Baseline Model

### 4.1 Training Parameters

The following settings were used to train my baseline model for 30 epochs.

| Parameter | Value |
| --- | --- |
| Model | YOLO11n |
| Initialization | Pretrained weights |
| Image resolution | 640 × 640 |
| Batch size | 4 |
| Maximum epochs | 30 |
| Early stopping patience | 10 |
| Optimizer | Auto |
| Configured initial learning rate | 0.01 (ignored when optimizer is automatic) |
| Learning rate schedule | Linear |
| Final learning rate factor | 0.01 |
| Warm-up epochs | 3 |
| Weight decay | 0.0005 |
| Mosaic augmentation | 1.0 |
| Close mosaic | Final 10 epochs |
| Mixup | 0 |
| Horizontal flip probability | 0.5 |
| Random seed | 1 |
| Data loader workers | 0 |
| Vertical flip probability | 0.0 |
| Scale augmentation | 0.5 |
| Translation augmentation | 0.1 |
| Rotation (degrees) | 0.0 |
| HSV hue / saturation / value | 0.015 / 0.7 / 0.4 |

### 4.2 Evaluation Metrics

The performance metrics in the results tables were calculated on the validation dataset at the epoch with the highest mAP@50–95 for each run. All models except the large model achieved their best mAP@50–95 at the final epoch. The independent test dataset was reserved for final evaluation but was not used to evaluate the proposed optimized model.

| Metric | Description |
| --- | --- |
| Precision | Fraction of predicted detections that are correct |
| Recall | Fraction of ground-truth objects that are correctly detected |
| mAP@50 | Mean average precision at an IoU threshold of 0.50 |
| mAP@50–95 | Mean average precision across IoU thresholds from 0.50 to 0.95 in increments of 0.05 |

### 4.3 Baseline Results

| Metric | 30-epoch baseline |
| --- | ---: |
| Precision | 0.41152 |
| Recall | 0.31032 |
| mAP@50 | 0.29172 |
| mAP@50–95 | 0.16051 |
| Epochs completed | 30 |
| Training time | 7 h 16 min 9 s |

## 5. Experimental Design

I performed 12 experiments to see how changing the batch size, learning rate schedule, image resolution, model size, mosaic augmentation, and weight decay affected model performance. Each experiment was designed to change one variable at a time relative to the baseline.

| Experiment | Variable | Baseline | Modified value |
| --- | --- | --- | --- |
| 1 — Batch size 2 | Batch size | 4 | 2 |
| 2 — Batch size 8 | Batch size | 4 | 8 |
| 3 — Cosine LR schedule | Learning rate schedule | Linear | Cosine |
| 4 — IMGRES 480 | Image resolution | 640 | 480 |
| 5 — IMGRES 960 | Image resolution | 640 | 960 |
| 6 — Small model | Model size | Nano | Small |
| 7 — Medium model | Model size | Nano | Medium |
| 8 — Large model | Model size | Nano | Large |
| 9 — Mosaic 0 | Mosaic | 1.0 | 0.0 |
| 10 — Mosaic 0.5 | Mosaic | 1.0 | 0.5 |
| 11 — Weight decay 0.001 | Weight decay | 0.0005 | 0.001 |
| 12 — Weight decay 0.005 | Weight decay | 0.0005 | 0.005 |

<!-- Experiment settings are inferred from the provided script names. Confirm against individual scripts or saved args.yaml files, including whether other settings were held constant. Numbering groups experiments by variable, not execution order. -->

### 5.1 Batch Size

I tested batch sizes of 2 and 8 to see how using fewer or more images per batch affected training stability, detection performance, and training time.

### 5.2 Learning Rate Scheduling

I tested a cosine learning rate schedule instead of the linear schedule used in the baseline to see whether changing how the learning rate decreases throughout training improved convergence or detection performance.

### 5.3 Image Resolution

I tested image resolutions of 480 × 480 and 960 × 960. Since the dataset contains a lot of small objects, I wanted to see whether increasing the resolution would preserve more detail and improve detection accuracy. I also wanted to see how much training time could be saved by reducing the resolution.

### 5.4 Model Size

I tested the small, medium, and large versions of YOLOv11 to see whether increasing model capacity would improve detection accuracy. Larger models can learn more complex features but also take longer to train.

### 5.5 Mosaic Augmentation

Mosaic augmentation combines multiple images during training, exposing the model to objects at different scales and in different contexts. I tested mosaic probabilities of 0.0 and 0.5 to see whether reducing the amount of augmentation affected performance. In the baseline, mosaic was disabled during the final 10 epochs.

### 5.6 Weight Decay

I increased weight decay to 0.001 and 0.005 to see whether stronger regularization would reduce overfitting and improve performance on the validation dataset.

## 6. Experimental Results

The following table shows the validation metrics at the epoch with the highest mAP@50–95 for each model. Training time refers to the full run. I used mAP@50–95 as the main metric for comparing the models.

| Experiment | mAP@50–95 | mAP@50 | Precision | Recall | Time (h) |
|---|---:|---:|---:|---:|---:|
| **Baseline** | **0.1605** | **0.2917** | **0.4115** | **0.3103** | **7.27** |
| Batch size 2 | 0.1552 | 0.2826 | 0.4035 | 0.2987 | 7.36 |
| Batch size 8 | 0.1640 | 0.2961 | 0.4236 | 0.3095 | 7.69 |
| Cosine LR | 0.1611 | 0.2921 | 0.4027 | 0.3106 | 7.29 |
| Resolution 480 | 0.1157 | 0.2187 | 0.3363 | 0.2506 | 4.24 |
| Resolution 960 | 0.2324 | 0.3969 | 0.5196 | 0.3791 | 16.98 |
| Small model | 0.2164 | 0.3736 | 0.5063 | 0.3676 | 15.82 |
| **Medium model** | **0.2639** | **0.4429** | **0.5650** | **0.4294** | **39.71** |
| Large model | 0.2536 | 0.4292 | 0.5375 | 0.4192 | 31.59 |
| Mosaic 0 | 0.1566 | 0.2855 | 0.4142 | 0.3010 | 7.05 |
| Mosaic 0.5 | 0.1591 | 0.2885 | 0.4000 | 0.3096 | 7.20 |
| Weight decay 0.001 | 0.1621 | 0.2926 | 0.4126 | 0.3141 | 7.35 |
| Weight decay 0.005 | 0.1617 | 0.2926 | 0.4044 | 0.3145 | 7.44 |

Increasing model size and image resolution had the greatest effect on detection performance. The medium model performed the best, with a mAP@50–95 of 0.2639 compared with 0.1605 for the baseline, a relative improvement of 64.4%. Increasing the image resolution to 960 × 960 also improved performance considerably, whereas reducing it to 480 × 480 gave the worst result. This makes sense given the number of small objects in the VisDrone dataset.

Increasing the batch size to 8, using cosine learning rate scheduling, and increasing weight decay to 0.001 gave small improvements. Reducing mosaic augmentation slightly decreased performance. Since I only ran each configuration once, it is difficult to tell whether the smaller differences would be consistent across repeated runs.

## 7. Discussion

### 7.1 Convergence

Of the 13 tested models, 12 achieved their best validation mAP@50–95 at the 30th and final epoch. This suggests that some of the models may not have fully converged within 30 epochs. In most of my loss plots, the validation and training losses get closer to each other at around 30 epochs or just before. However, this does not necessarily mean the models have converged, since convergence also depends on whether the losses have started to level off.

I used 30 epochs as a baseline and chose not to experiment with this value to reduce training time and allow me to perform more experiments. Additional training may have improved detection accuracy for some models. If I were to do this project again, this is something I would investigate.

### 7.2 Overfitting and Underfitting

The improvement in performance associated with increasing model size suggests that the baseline model may have been underfitting due to its limited capacity. In the baseline loss plot, the validation loss is noticeably higher than the training loss, and the gap between the two does not appear to change much. This gap indicates that the model performs better on the training data than on the validation data, but it does not confirm underfitting on its own. Since the dataset contains a lot of small objects, I think the nano model may have been too small to learn some of the more complex features needed to detect these objects.

In contrast, the training and validation losses in the small model, medium model, batch size 8, mosaic 0, and image resolution 480 experiments get closer together just before 30 epochs and then begin to diverge. The loss curves are still quite close to each other, but the increase in validation loss suggests that these models may be starting to overfit. Continuing to train them without changing the training parameters could increase overfitting, although it is difficult to say whether detection performance would stop improving without training for longer.

Based on these results, I think using a slightly larger model and adjusting some of the training parameters could improve performance without drastically increasing training time. Although the medium model performed the best, I would consider using the small model for further experiments because it took considerably less time to train.

## 8. Final Model Evaluation

If I had more time, I would have trained another model using a combination of the settings that performed the best in my experiments and evaluated it on the test dataset. I would probably use the small model instead of the medium model because of the significant difference in training time.

The following are the proposed training settings. These settings were not tested together, so it is not yet known whether combining them would improve model performance.

```python
MODEL = "yolo11s.pt"  # Proposed smaller alternative to YOLO11m
EPOCHS = 30
PATIENCE = 10
IMAGE_SIZE = 960
BATCH_SIZE = 8
SEED = 1
WORKERS = 0

# Learning rate and regularization
OPTIMIZER = "auto"
LEARNING_RATE = 0.01
FINAL_LR_FACTOR = 0.01
COSINE_LR = True
WARMUP_EPOCHS = 3.0
WEIGHT_DECAY = 0.001

# Data augmentation
MOSAIC = 1.0
CLOSE_MOSAIC = 10
MIXUP = 0.0
FLIP_LR = 0.5
FLIP_UD = 0.0
SCALE = 0.5
TRANSLATE = 0.1
DEGREES = 0.0
HSV_H = 0.015
HSV_S = 0.7
HSV_V = 0.4
```

## 9. Conclusion

The main finding of this project was that increasing model size and image resolution had a much greater effect on detection performance than the other parameters I tested. The medium model achieved the highest validation mAP@50–95 (0.2639), but it also took approximately 39.71 hours to train. The small model achieved a mAP@50–95 of 0.2164 and took 15.82 hours to train, which is why I would likely use this model for further experiments.

If I were to continue this project, I would investigate the effects of training for more epochs, repeat experiments to see whether the smaller improvements are consistent, and test combinations of the best-performing parameters. I was unable to train and test the proposed optimized model due to time constraints, so these conclusions are based on validation performance rather than an independent test dataset.

## 10. Reproducing the Experiments

### 10.1 Training Procedure

1. Download the VisDrone image detection dataset.
2. Convert the original annotations into YOLO format.
3. Update the dataset paths in `visdrone_local.yaml`.
4. Update the project path and experiment settings in the training script as necessary.
5. Run the desired experiment from the project directory.

### 10.2 Saved Results

The baseline script saves its training run under `runs/baseline_30epochs` (or a unique suffixed directory if that name already exists). Depending on the run, the output directory contains:

| File | Description |
| --- | --- |
| `results.csv` | Per-epoch training and validation metrics |
| `results.png` | Training and validation curves and metrics |
| `box_loss_curve.png` | Training and validation bounding-box loss |
| `cls_loss_curve.png` | Training and validation classification loss |
| `dfl_loss_curve.png` | Training and validation distribution focal loss |
| `combined_loss_curve.png` | Sum of the three reported training and validation loss components |
| `args.yaml` | Recorded training configuration |
| `weights/best.pt` | Best saved model checkpoint |
| `weights/last.pt` | Final saved model checkpoint |

## 11. References

- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics GitHub repository](https://github.com/ultralytics/ultralytics)
- [VisDrone dataset repository](https://github.com/VisDrone/VisDrone-Dataset)
