import subprocess
from pathlib import Path
from datetime import datetime
import time

PROJECT = Path(r"C:\Users\ehendr02\Desktop\CMPE 401\IDP 1")
FOLDER = PROJECT / "Code"
PYTHON = PROJECT / ".venv" / "Scripts" / "python.exe"

EXPERIMENTS = [
    "baseline.py",
    "batch size 2.py",
    "batch size 8.py",
    "IMGRES 480.py",
    "IMGRES 960.py",
    "Cosine LR sched.py",
    "Mosaic 0.5.py",
    "moasic 0.py",
    "WEIGHT_DECAY 0.001.py",
    "WEIGHT_DECAY 0.005.py",
    "small model.py",
    "medium model.py",
    "large model.py",
]


def main():
    # Check all paths before beginning the queue.
    missing = [p for p in [PYTHON, *(FOLDER / s for s in EXPERIMENTS)] if not p.is_file()]
    if missing:
        print("Missing files (check spelling):")
        for p in missing:
            print(p)
        return 1

    log_dir = PROJECT / "queue_logs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=False)
    summary = log_dir / "summary.txt"
    failures = []

    def report(message):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
        print(line, flush=True)
        with summary.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    for i, experiment in enumerate(EXPERIMENTS, 1):
        report(f"STARTING {i}/{len(EXPERIMENTS)}: {experiment}")
        start = time.monotonic()
        log = log_dir / f"{i:02d}_{Path(experiment).stem}.txt"
        try:
            with log.open("w", encoding="utf-8") as f:
                result = subprocess.run(
                    [str(PYTHON), "-u", str(FOLDER / experiment)],
                    cwd=PROJECT,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            status = "COMPLETE" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
            if result.returncode != 0:
                failures.append(experiment)
        except OSError as exc:
            status = f"FAILED ({exc})"
            failures.append(experiment)
        report(f"{status}: {experiment} | {(time.monotonic()-start)/3600:.2f} hours | Log: {log.name}")

    report(f"QUEUE FINISHED: {len(EXPERIMENTS)-len(failures)} successful, {len(failures)} failed")
    for experiment in failures:
        report(f"Failed: {experiment}")
    print(f"Logs saved in: {log_dir}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
