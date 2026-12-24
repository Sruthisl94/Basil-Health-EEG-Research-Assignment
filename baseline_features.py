
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.integrate import trapezoid


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "windowed"

SIGNAL_FILE = DATA_DIR / "eeg_windows.npz"
METADATA_FILE = DATA_DIR / "window_metadata.csv"

OUTPUT_FILE = DATA_DIR / "baseline_features.csv"

SFREQ = 160

# Frequency bands in Hz
BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 40)
}

CHANNELS = ["Fp1", "Fp2"]


# --------------------------------------------------
# Calculate absolute and relative band power
# --------------------------------------------------

def calculate_band_power(signal):

    frequencies, psd = welch(
        signal,
        fs=SFREQ,
        window="hann",
        nperseg=512,
        noverlap=256,
        detrend="constant",
        scaling="density"
    )

    absolute_power = {}

    for band_name, (low, high) in BANDS.items():

        mask = (
            (frequencies >= low) &
            (frequencies <= high)
        )

        power = trapezoid(
            psd[mask],
            frequencies[mask]
        )

        absolute_power[band_name] = power

    # Total power across the five defined bands
    total_power = sum(absolute_power.values())

    relative_power = {}

    for band_name, power in absolute_power.items():

        if total_power > 0:
            relative_power[band_name] = power / total_power
        else:
            relative_power[band_name] = np.nan

    return absolute_power, relative_power


# --------------------------------------------------
# Calculate Hjorth parameters
# --------------------------------------------------

def calculate_hjorth(signal):

    activity = np.var(signal)

    first_derivative = np.diff(signal) * SFREQ
    second_derivative = np.diff(first_derivative) * SFREQ

    variance_first = np.var(first_derivative)
    variance_second = np.var(second_derivative)

    if activity > 0:
        mobility = np.sqrt(variance_first / activity)
    else:
        mobility = np.nan

    if variance_first > 0 and np.isfinite(mobility):
        mobility_derivative = np.sqrt(
            variance_second / variance_first
        )
        complexity = mobility_derivative / mobility
    else:
        complexity = np.nan

    return {
        "activity": activity,
        "mobility": mobility,
        "complexity": complexity
    }


# --------------------------------------------------
# Calculate all features for one window
# --------------------------------------------------

def extract_features(signal):

    absolute, relative = calculate_band_power(signal)
    hjorth = calculate_hjorth(signal)

    features = {}

    for band in BANDS:

        features[f"{band}_abs"] = absolute[band]
        features[f"{band}_rel"] = relative[band]

    features.update(hjorth)

    return features


# --------------------------------------------------
# Load windowed EEG and metadata
# --------------------------------------------------

print("Loading windowed EEG data...")

data = np.load(SIGNAL_FILE)
signals = data["signals"]

metadata = pd.read_csv(METADATA_FILE)

print("Signal array shape:", signals.shape)
print("Metadata shape:", metadata.shape)

if len(signals) != len(metadata):
    raise ValueError(
        "Signal and metadata row counts do not match."
    )

if signals.shape[1] != 960:
    raise ValueError(
        "Unexpected window length. Expected 960 samples."
    )


# --------------------------------------------------
# Extract features from every channel-specific window
# --------------------------------------------------

feature_rows = []

for index, signal in enumerate(signals):

    info = metadata.iloc[index]

    features = extract_features(signal)

    row = {
        "subject": info["subject"],
        "run": info["run"],
        "condition": info["condition"],
        "window": info["window"],
        "start_time_s": info["start_time_s"],
        "end_time_s": info["end_time_s"],
        "channel": info["channel"]
    }

    row.update(features)

    feature_rows.append(row)

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/{len(signals)} windows")


features_df = pd.DataFrame(feature_rows)


# --------------------------------------------------
# Combine Fp1 and Fp2 into paired observations
# --------------------------------------------------

id_columns = [
    "subject",
    "run",
    "condition",
    "window",
    "start_time_s",
    "end_time_s"
]

feature_columns = [
    "delta_abs", "delta_rel",
    "theta_abs", "theta_rel",
    "alpha_abs", "alpha_rel",
    "beta_abs", "beta_rel",
    "gamma_abs", "gamma_rel",
    "activity", "mobility", "complexity"
]

fp1_df = features_df[
    features_df["channel"] == "Fp1"
][id_columns + feature_columns].copy()

fp2_df = features_df[
    features_df["channel"] == "Fp2"
][id_columns + feature_columns].copy()

fp1_df = fp1_df.rename(
    columns={
        col: f"Fp1_{col}" for col in feature_columns
    }
)

fp2_df = fp2_df.rename(
    columns={
        col: f"Fp2_{col}" for col in feature_columns
    }
)

baseline_df = pd.merge(
    fp1_df,
    fp2_df,
    on=id_columns,
    how="outer",
    validate="one_to_one",
    indicator=True
)

if not (baseline_df["_merge"] == "both").all():
    raise ValueError(
        "Some Fp1 and Fp2 windows could not be paired."
    )

baseline_df = baseline_df.drop(columns="_merge")

baseline_df = baseline_df.sort_values(
    ["subject", "run", "window"]
).reset_index(drop=True)


# --------------------------------------------------
# Save final feature table
# --------------------------------------------------

baseline_df.to_csv(OUTPUT_FILE, index=False)

print("\n========== BASELINE FEATURE SUMMARY ==========")

print("Total paired observations:", len(baseline_df))
print("Number of subjects:", baseline_df["subject"].nunique())
print("Feature columns:", len(feature_columns) * 2)

print("\nFinal table shape:", baseline_df.shape)

print("\nObservations by condition:")
print(baseline_df["condition"].value_counts())

print("\nMissing values:")
print(baseline_df.isna().sum().sum())

print("\nSaved to:", OUTPUT_FILE)
print("==============================================")
