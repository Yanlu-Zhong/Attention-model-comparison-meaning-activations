import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "scripts/00_generate_synthetic_data.py",
    "scripts/01_build_time_bins.py",
    "scripts/02_compare_timecourse_models.py",
    "scripts/03_extract_dynamic_metrics.py",
    "scripts/04_train_ml_baseline.py",
    "scripts/05_make_figures.py",
]

if __name__ == "__main__":
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    for script in SCRIPTS:
        print(f"Running {script}...")
        subprocess.check_call([sys.executable, script])
    print("Pipeline complete.")
