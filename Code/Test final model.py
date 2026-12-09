from pathlib import Path
from ultralytics import YOLO
import torch
import pandas as pd

# ==================== SETTINGS MENU ====================

PROJECT = Path(r"C:\Users\ehendr02\Desktop\CMPE 401\IDP 1")

MODEL = PROJECT / "runs" / "final model" / "weights" / "best.pt"
DATA = PROJECT / "visdrone_local.yaml"

IMAGE_SIZE = 640
BATCH_SIZE = 4

RUN_NAME = "final_model_test"

# =======================================================

if __name__ == "__main__":

    device = 0 if torch.cuda.is_available() else "cpu"

    # Load trained model
    model = YOLO(str(MODEL))

    # Evaluate on unseen test data
    metrics = model.val(
        data=str(DATA),
        split="test",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=device,
        workers=0,
        plots=True,
        project=str(PROJECT / "test_results"),
        name=RUN_NAME
    )

    # Extract performance metrics
    results = {
        "Precision": metrics.box.mp,
        "Recall": metrics.box.mr,
        "mAP50": metrics.box.map50,
        "mAP50-95": metrics.box.map
    }

    # Display results
    print("\nFINAL TEST RESULTS")

    for metric, value in results.items():
        print(f"{metric}: {value * 100:.2f}%")

    # Save results to CSV
    output_folder = Path(metrics.save_dir)

    df = pd.DataFrame([results])
    df.to_csv(output_folder / "test_metrics.csv", index=False)

    print(f"\nResults saved in: {output_folder}")