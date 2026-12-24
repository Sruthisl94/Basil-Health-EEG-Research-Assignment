
import os
import re
import numpy as np
import pandas as pd
import mne

# --------------------------------------------------
# Configuration
# --------------------------------------------------

SUBJECTS = range(21, 51)
RUNS = [1, 2]

DATA_PATH = "data/eegbci"
OUTPUT_FILE = "audit.csv"

TARGET_CHANNELS = ["Fp1", "Fp2"]

# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def find_channel(raw, target):
    """Find a channel despite punctuation or naming differences."""

    matches = []

    for channel in raw.ch_names:
        normalized = re.sub(r"[^a-z0-9]", "", channel.lower())

        if normalized == target.lower():
            matches.append(channel)

    return matches[0] if matches else None


def inspect_channel(raw, channel):
    """Calculate signal-quality statistics."""

    signal = raw.get_data(picks=[channel])[0] * 1e6

    # Consecutive identical samples
    differences = np.diff(signal)
    zero_diff = differences == 0

    # Longest consecutive sequence of identical samples
    padded = np.r_[False, zero_diff, False]
    changes = np.diff(padded.astype(int))

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    longest_flat = (
        int(np.max(ends - starts)) if len(starts) else 0
    )

    # Possible endpoint plateaus
    # Three or more consecutive samples at the signal minimum/maximum
    min_mask = signal == np.min(signal)
    max_mask = signal == np.max(signal)
    
    def has_plateau(mask, minimum_length=3):
         padded = np.r_[False, mask, False]
         changes = np.diff(padded.astype(int))

         starts = np.where(changes == 1)[0]
         ends = np.where(changes == -1)[0]

         lengths=ends-starts

         return bool(np.any(lengths >= minimum_length))

    

    extreme_plateau = (
        has_plateau(min_mask) or has_plateau(max_mask)
        
    )

    return {
        "mean_uV": np.mean(signal),
        "std_uV": np.std(signal),
        "minimum_uV": np.min(signal),
        "maximum_uV": np.max(signal),
        "peak_to_peak_uV": np.ptp(signal),

        "NaN_count": np.isnan(signal).sum(),
        "Inf_count": np.isinf(signal).sum(),

        "identical_consecutive_samples": np.sum(zero_diff),
        "longest_flat_samples": longest_flat,
        "longest_flat_duration_s": longest_flat / raw.info["sfreq"],

        "samples_above_100uV": np.sum(np.abs(signal) > 100),
        "samples_above_200uV": np.sum(np.abs(signal) > 200),

        "possible_endpoint_plateau": extreme_plateau
    }


# --------------------------------------------------
# Main audit
# --------------------------------------------------

audit_rows = []

for subject in SUBJECTS:

    print(f"\nAuditing subject {subject}...")

    row = {
        "subject": subject,
        "runs_loaded": "",
        "failed_runs": "",
        "sampling_rate_Hz": "",
        "number_of_channels": "",
        "channel_names": "",
        "duration_R01_s": "",
        "duration_R02_s": "",
        "anomalies": ""
    }

    loaded_runs = []
    failed_runs = []
    anomalies = []

    try:
        files = mne.datasets.eegbci.load_data(
            subjects=[subject],
            runs=RUNS,
            path=DATA_PATH,
            verbose=False
        )

        for file_path in files:

            filename = os.path.basename(file_path)

            match = re.search(r"R(\d+)", filename)

            if match is None:
                continue

            run_number = int(match.group(1))

            try:
                raw = mne.io.read_raw_edf(
                    file_path,
                    preload=True,
                    verbose="ERROR"
                )

                run_name = f"R{run_number:02d}"

                loaded_runs.append(run_number)

                sfreq = raw.info["sfreq"]
                duration = raw.n_times / sfreq

                row[f"duration_{run_name}_s"] = duration

                if row["sampling_rate_Hz"] == "":
                    row["sampling_rate_Hz"] = sfreq
                    row["number_of_channels"] = len(raw.ch_names)
                    row["channel_names"] = "; ".join(raw.ch_names)

                # Check consistency between runs
                if not np.isclose(sfreq, row["sampling_rate_Hz"]):
                    anomalies.append(
                        f"{run_name}: sampling-rate mismatch"
                    )

                # Inspect Fp1 and Fp2
                for target in TARGET_CHANNELS:

                    channel = find_channel(raw, target)

                    if channel is None:
                        anomalies.append(
                            f"{run_name}: {target} missing"
                        )
                        continue

                    stats = inspect_channel(raw, channel)

                    for key, value in stats.items():
                        row[f"{run_name}_{target}_{key}"] = value

                    if stats["NaN_count"] > 0:
                        anomalies.append(
                            f"{run_name}-{target}: NaN values"
                        )

                    if stats["Inf_count"] > 0:
                        anomalies.append(
                            f"{run_name}-{target}: infinite values"
                        )

                    if stats["longest_flat_duration_s"] > 0.5:
                        anomalies.append(
                            f"{run_name}-{target}: flat stretch >0.5 s"
                        )

                    if stats["samples_above_100uV"] > 0:
                        anomalies.append(
                            f"{run_name}-{target}: samples above ±100 µV"
                        )

                    if stats["possible_endpoint_plateau"]:
                        anomalies.append(
                            f"{run_name}-{target}: possible endpoint plateau"
                        )

                del raw

            except Exception as error:
                failed_runs.append(run_number)
                anomalies.append(
                    f"R{run_number:02d}: loading/inspection error: {error}"
                )

    except Exception as error:
        anomalies.append(f"Subject loading error: {error}")

    # Record missing runs
    for run in RUNS:
        if run not in loaded_runs and run not in failed_runs:
            failed_runs.append(run)

    row["runs_loaded"] = ", ".join(
        f"R{run:02d}" for run in sorted(set(loaded_runs))
    )

    row["failed_runs"] = ", ".join(
        f"R{run:02d}" for run in sorted(set(failed_runs))
    )

    row["anomalies"] = "; ".join(anomalies) if anomalies else "None detected"

    audit_rows.append(row)

    print("Loaded:", row["runs_loaded"])
    print("Anomalies:", row["anomalies"])


# --------------------------------------------------
# Save audit.csv
# --------------------------------------------------

df = pd.DataFrame(audit_rows)

df.to_csv(OUTPUT_FILE, index=False)

print("\n===================================")
print("AUDIT COMPLETED")
print("===================================")
print("Total subjects:", len(df))
print("CSV saved to:", os.path.abspath(OUTPUT_FILE))
print("Subjects with anomalies:",
      (df["anomalies"] != "None detected").sum())
