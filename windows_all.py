
from pathlib import Path
import re

import mne
import numpy as np
import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    PROJECT_DIR
    / "data"
    / "eegbci"
    / "MNE-eegbci-data"
    / "files"
    / "eegmmidb"
    / "1.0.0"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "windowed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUBJECTS = range(21, 51)
RUNS = [1, 2]
EXPECTED_SFREQ = 160
WINDOW_SECONDS = 6

SAMPLES_PER_WINDOW = EXPECTED_SFREQ * WINDOW_SECONDS
TARGET_CHANNELS = ["Fp1", "Fp2"]

# --------------------------------------------------
# Find EDF files
# --------------------------------------------------

edf_files = {}

for file_path in DATA_DIR.rglob("*.edf"):
    match = re.fullmatch(r"S(\d{3})R(\d{2})", file_path.stem)

    if match:
        subject = int(match.group(1))
        run = int(match.group(2))

        if subject in SUBJECTS and run in RUNS:
            edf_files[(subject, run)] = file_path


# --------------------------------------------------
# Process recordings
# --------------------------------------------------

all_signals = []
metadata = []
processing_log = []

for subject in SUBJECTS:

    for run in RUNS:

        key = (subject, run)
        file_path = edf_files.get(key)

        condition = "Eyes open" if run == 1 else "Eyes closed"

        if file_path is None:
            processing_log.append({
                "subject": subject,
                "run": run,
                "status": "Missing EDF file",
                "details": ""
            })
            continue

        print(f"Processing subject {subject}, run {run}...")

        try:
            raw = mne.io.read_raw_edf(
                file_path,
                preload=True,
                verbose=False
            )

            sfreq = raw.info["sfreq"]

            if sfreq != EXPECTED_SFREQ:
                processing_log.append({
                    "subject": subject,
                    "run": run,
                    "status": "Unexpected sampling rate",
                    "details": f"Found {sfreq} Hz"
                })
                continue

            # Normalise channel names to handle punctuation
            channel_map = {
                "".join(
                    ch.lower() for ch in original_name
                    if ch.isalnum()
                ): original_name
                for original_name in raw.ch_names
            }

            # Identify original Fp1 and Fp2 channel names
            fp1_name = channel_map.get("fp1")
            fp2_name = channel_map.get("fp2")
            if fp1_name is None or fp2_name is None:
                processing_log.append({
                    "subject": subject,
                    "run": run,
                    "status": "Missing Fp1 or Fp2",
                    "details": f"Available channels: {raw.ch_names}"
                })
                continue


            #Apply 1-40Hz band-pass filtering

            raw.filter(
                l_freq=1.0,
                h_freq=40.0,
                picks=[fp1_name, fp2_name],
                method="fir",
                phase="zero",
                fir_design="firwin",
                verbose=False

            )
            
            
            
            
            n_samples = raw.n_times
            n_windows = n_samples // SAMPLES_PER_WINDOW

            if n_windows == 0:
                processing_log.append({
                    "subject": subject,
                    "run": run,
                    "status": "Recording too short",
                    "details": f"{n_samples} samples"
                })
                continue

            channels_found = []

            for target_channel in TARGET_CHANNELS:

                original_name = channel_map.get(
                    target_channel.lower()
                )

                if original_name is None:
                    processing_log.append({
                        "subject": subject,
                        "run": run,
                        "status": f"Missing channel {target_channel}",
                        "details": f"Available channels: {raw.ch_names}"
                    })
                    continue

                channels_found.append(target_channel)

                # Convert volts to microvolts
                signal = (
                    raw.get_data(picks=[original_name])[0]
                    * 1e6
                )

                # Discard incomplete trailing samples
                signal = signal[
                    :n_windows * SAMPLES_PER_WINDOW
                ]

                windows = signal.reshape(
                    n_windows,
                    SAMPLES_PER_WINDOW
                )

                for window_index, window in enumerate(windows):

                    all_signals.append(
                        window.astype(np.float32)
                    )

                    metadata.append({
                        "subject": subject,
                        "run": run,
                        "condition": condition,
                        "channel": target_channel,
                        "original_channel_name": original_name,
                        "window": window_index + 1,
                        "start_time_s": (
                            window_index * WINDOW_SECONDS
                        ),
                        "end_time_s": (
                            (window_index + 1) * WINDOW_SECONDS
                        ),
                        "n_samples": len(window)
                    })

            processing_log.append({
                "subject": subject,
                "run": run,
                "status": "Processed",
                "details": (
                    f"{n_windows} windows; "
                    f"channels found: {channels_found}"
                )
            })

        except Exception as error:
            processing_log.append({
                "subject": subject,
                "run": run,
                "status": "Processing error",
                "details": str(error)
            })


# --------------------------------------------------
# Save results
# --------------------------------------------------

if all_signals:

    signals = np.stack(all_signals)

    metadata_df = pd.DataFrame(metadata)

    np.savez_compressed(
        OUTPUT_DIR / "eeg_windows.npz",
        signals=signals
    )

    metadata_df.to_csv(
        OUTPUT_DIR / "window_metadata.csv",
        index=False
    )

else:
    print("No windows were generated.")

pd.DataFrame(processing_log).to_csv(
    OUTPUT_DIR / "processing_log.csv",
    index=False
)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\n========== WINDOWING SUMMARY ==========")

print("Total windows:", len(all_signals))
print("Signal array shape:", (
    np.stack(all_signals).shape if all_signals else None
))

if all_signals:
    print("Samples per window:", signals.shape[1])

    print("\nWindows by condition:")
    print(metadata_df["condition"].value_counts())

    print("\nWindows by channel:")
    print(metadata_df["channel"].value_counts())

print("\nOutput directory:", OUTPUT_DIR)
print("=======================================")
