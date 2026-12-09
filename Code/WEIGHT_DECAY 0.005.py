from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO

# ==================== SETTINGS MENU ====================
PROJECT = Path(r'C:\Users\ehendr02\Desktop\CMPE 401\IDP 1')
DATA = PROJECT / 'visdrone_local.yaml'
RUN_NAME = 'WEIGHT_DECAY 0.005'  # Change for each experiment
MODEL = 'yolo11n.pt'            # n, s, m: yolo11n.pt, yolo11s.pt, yolo11m.pt

EPOCHS = 30
PATIENCE = 10
IMAGE_SIZE = 640
BATCH_SIZE = 4
SEED = 1
WORKERS = 0

# Learning rate and regularization
OPTIMIZER = 'auto'  # Use 'SGD' or 'AdamW' for controlled LR experiments
LEARNING_RATE = 0.01  # lr0; ignored when optimizer='auto'
FINAL_LR_FACTOR = 0.01  # lrf: final LR / initial LR
COSINE_LR = False       # False = linear schedule; True = cosine
WARMUP_EPOCHS = 3.0
WEIGHT_DECAY = 0.005

# Data augmentation (Ultralytics standard detection defaults)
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
# =======================================================


def save_loss_curves(run_dir):
    csv_path = run_dir / 'results.csv'
    with csv_path.open(newline='', encoding='utf-8-sig') as f:
        rows = [{k.strip(): float(v) for k, v in row.items() if k and v and v.strip()}
                for row in csv.DictReader(f)]
    if not rows:
        raise ValueError(f'No training results in {csv_path}')
    epochs = [row['epoch'] for row in rows]
    for loss, title in [('box_loss', 'Bounding box loss'),
                        ('cls_loss', 'Classification loss'),
                        ('dfl_loss', 'Distribution focal loss')]:
        train_key, val_key = f'train/{loss}', f'val/{loss}'
        if not all(train_key in row and val_key in row for row in rows):
            print(f'Skipping {loss}: columns unavailable')
            continue
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, [row[train_key] for row in rows], label='Training loss')
        plt.plot(epochs, [row[val_key] for row in rows], label='Validation loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(title)
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(run_dir / f'{loss}_curve.png', dpi=300)
        plt.close()

    keys = [f'{split}/{loss}' for split in ('train', 'val')
            for loss in ('box_loss', 'cls_loss', 'dfl_loss')]
    if all(all(k in row for k in keys) for row in rows):
        plt.figure(figsize=(8, 5))
        for split, label in [('train', 'Training loss'), ('val', 'Validation loss')]:
            plt.plot(epochs, [sum(row[k] for k in keys if k.startswith(split + '/'))
                              for row in rows], label=label)
        plt.xlabel('Epoch')
        plt.ylabel('Sum of reported loss components')
        plt.title('Combined training and validation loss')
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(run_dir / 'combined_loss_curve.png', dpi=300)
        plt.close()


if __name__ == '__main__':
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f'Training device: {device}')
    if OPTIMIZER == 'auto':
        print('Automatic optimizer selected: Ultralytics chooses the initial learning rate.')
    model = YOLO(MODEL)
    model.train(
        data=str(DATA), epochs=EPOCHS, patience=PATIENCE,
        imgsz=IMAGE_SIZE, batch=BATCH_SIZE, workers=WORKERS,
        device=device, seed=SEED, plots=True,
        optimizer=OPTIMIZER, lr0=LEARNING_RATE, lrf=FINAL_LR_FACTOR,
        cos_lr=COSINE_LR, warmup_epochs=WARMUP_EPOCHS,
        weight_decay=WEIGHT_DECAY, mosaic=MOSAIC, close_mosaic=CLOSE_MOSAIC,
        mixup=MIXUP, fliplr=FLIP_LR, flipud=FLIP_UD, scale=SCALE,
        translate=TRANSLATE, degrees=DEGREES, hsv_h=HSV_H, hsv_s=HSV_S, hsv_v=HSV_V,
        project=str(PROJECT / 'runs'), name=RUN_NAME, exist_ok=False,
    )
    run_dir = Path(model.trainer.save_dir)
    save_loss_curves(run_dir)
    print(f'Results saved to: {run_dir}')
