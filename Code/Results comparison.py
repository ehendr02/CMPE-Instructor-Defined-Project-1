from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ================= SETTINGS =================

PROJECT = Path(r"C:\Users\ehendr02\Desktop\CMPE 401\Instructor Defined Project 1")

RUNS = PROJECT / "runs"
OUTPUT = PROJECT / "Experiment_Comparison"

BASELINE = "baseline_30epochs"

OUTPUT.mkdir(parents=True, exist_ok=True)

# ============================================

all_results = []

for csv_file in sorted(RUNS.rglob("results.csv")):

    run_name = csv_file.parent.name

    try:
        df = pd.read_csv(csv_file)
        df.columns = df.columns.str.strip()

        metric = "metrics/mAP50-95(B)"

        if df.empty or metric not in df.columns:
            print(f"Skipping {run_name}: missing results")
            continue

        df = df.apply(pd.to_numeric, errors="coerce")

        if df[metric].notna().sum() == 0:
            continue

        # Find the epoch with the highest mAP50-95
        best = df.loc[df[metric].idxmax()]

        # Extract results from that epoch
        all_results.append({
            "Experiment": run_name,
            "Epochs_completed": len(df),
            "Best_epoch": int(best["epoch"]),
            "mAP50-95": best[metric],
            "mAP50": best.get("metrics/mAP50(B)"),
            "Precision": best.get("metrics/precision(B)"),
            "Recall": best.get("metrics/recall(B)"),
            "Train_box_loss": best.get("train/box_loss"),
            "Val_box_loss": best.get("val/box_loss"),
            "Train_cls_loss": best.get("train/cls_loss"),
            "Val_cls_loss": best.get("val/cls_loss"),
            "Train_dfl_loss": best.get("train/dfl_loss"),
            "Val_dfl_loss": best.get("val/dfl_loss"),
            "Final_mAP50-95": df[metric].iloc[-1],
            "Training_time_hours": (
                df["time"].iloc[-1] / 3600
                if "time" in df.columns else None
            )
        })

        print(f"Processed: {run_name}")

    except Exception as e:
        print(f"Error processing {run_name}: {e}")

# ================= RANK RESULTS =================

if not all_results:
    raise SystemExit("No valid results.csv files found.")

summary = pd.DataFrame(all_results)

summary = summary.sort_values(
    "mAP50-95", ascending=False
).reset_index(drop=True)

summary.insert(0, "Rank", range(1, len(summary) + 1))

# Compare against baseline
baseline = summary[summary["Experiment"] == BASELINE]

if not baseline.empty:

    baseline_map = baseline["mAP50-95"].iloc[0]

    summary["Improvement_pp"] = (
        summary["mAP50-95"] - baseline_map
    ) * 100

# Save full results
summary.to_csv(
    OUTPUT / "all_experiment_results.csv",
    index=False
)

# Create simplified comparison table
columns = [
    "Rank",
    "Experiment",
    "Best_epoch",
    "mAP50-95",
    "mAP50",
    "Precision",
    "Recall",
    "Training_time_hours"
]

if "Improvement_pp" in summary.columns:
    columns.append("Improvement_pp")

comparison = summary[columns]

comparison.to_csv(
    OUTPUT / "performance_comparison.csv",
    index=False
)

print("\n========== EXPERIMENT RANKING ==========\n")
print(comparison.round(4).to_string(index=False))

print("\nBest performing experiment:")
print(summary.iloc[0]["Experiment"])

# ================= COMPARISON PLOT =================

plt.figure(figsize=(12, 7))

colors = [
    "orange" if name == BASELINE else "steelblue"
    for name in summary["Experiment"]
]

plt.barh(
    summary["Experiment"],
    summary["mAP50-95"],
    color=colors
)

plt.gca().invert_yaxis()

plt.xlabel("Best validation mAP50-95")
plt.ylabel("Experiment")
plt.title("YOLOv11 Experimental Performance Comparison")

if not baseline.empty:
    plt.axvline(
        baseline_map,
        color="orange",
        linestyle="--",
        label="Baseline"
    )
    plt.legend()

plt.tight_layout()
plt.savefig(
    OUTPUT / "experiment_comparison.png",
    dpi=300
)
plt.close()

print(f"\nAll results saved to:\n{OUTPUT}")