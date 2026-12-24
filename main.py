
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime


# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"
WINDOW_DIR = DATA_DIR / "windowed"

WINDOW_DIR.mkdir(parents=True, exist_ok=True)

# Change the filename below if your actual script is named windows_all.py
PIPELINE = [
    ("Data quality assessment", "audit.py"),
    ("EEG preprocessing and windowing", "windows_all.py"),
    ("Baseline feature extraction", "baseline_features.py"),
    ("RQA and RN feature extraction", "recurrence_features.py"),
]

EXPECTED_OUTPUTS = [
    PROJECT_DIR / "audit.csv",
    WINDOW_DIR / "eeg_windows.npz",
    WINDOW_DIR / "window_metadata.csv",
    WINDOW_DIR / "processing_log.csv",
    WINDOW_DIR / "baseline_features.csv",
    WINDOW_DIR / "rqa_rn_features.csv",
]


# --------------------------------------------------
# Run individual analysis scripts
# --------------------------------------------------

def run_script(description, script_name):

    script_path = PROJECT_DIR / script_name

    if not script_path.exists():
        raise FileNotFoundError(
            f"Cannot find script: {script_path}"
        )

    print("\n" + "=" * 60)
    print(description)
    print("=" * 60)

    start = time.time()

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_DIR,
        check=True
    )

    elapsed = time.time() - start

    print(f"\nCompleted: {description}")
    print(f"Execution time: {elapsed / 60:.2f} minutes")


# --------------------------------------------------
# Main pipeline
# --------------------------------------------------

def main():

    total_start = time.time()

    print("=" * 60)
    print("Basil Health EEG Research Assessment Pipeline")
    print("=" * 60)

    print("Project directory:", PROJECT_DIR)
    print("Started:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    for description, script_name in PIPELINE:
        run_script(description, script_name)

    # --------------------------------------------------
    # Verify expected outputs
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("OUTPUT VERIFICATION")
    print("=" * 60)

    missing_outputs = []

    for output in EXPECTED_OUTPUTS:

        if output.exists() and output.stat().st_size > 0:
            print("[OK]", output.relative_to(PROJECT_DIR))
        else:
            print("[MISSING OR EMPTY]", output.relative_to(PROJECT_DIR))
            missing_outputs.append(output)

    total_elapsed = time.time() - total_start

    print("\n" + "=" * 60)
    print("PIPELINE SUMMARY")
    print("=" * 60)

    print(f"Total execution time: {total_elapsed / 60:.2f} minutes")
    print("Finished:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    if missing_outputs:
        raise RuntimeError(
            "Pipeline finished, but some expected outputs "
            "are missing or empty."
        )

    print("\nALL PIPELINE STAGES COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
