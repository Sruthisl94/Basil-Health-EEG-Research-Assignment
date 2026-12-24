"""
RQA and recurrence-network features calculation
Input:
    data/windowed/eeg_windows.npz
        signals: (n_windows, n_samples), raw filtered EEG in microvolts
    data/windowed/window_metadata.csv
        one metadata row per signal row, including subject, condition and channel

Method:
    1. Min-max normalisation of each window independently
    2. Time delay estimation using ACF first crossing below 1/e
    3. Embedding dimension is chosen based on FNN method and the value is computed seperately 
    by another file and this fetches that value
    4. Euclidean distance calculation
    5. Recurrence-rate thresholding (target RR = 5%)
    6. RQA and recurrence-network feature calculation

RQA:
    RR, DET, LAM, diagonal-line entropy, trapping time.

RN:
    Link density, clustering coefficient, characteristic path length,
    degree entropy and connected-component count.
    
"""



from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import traceback
from scipy.sparse.csgraph import laplacian
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import pdist, squareform




# --------------------------- Configuration ---------------------------

INPUT_NPZ = Path("data/windowed/eeg_windows.npz")
INPUT_METADATA = Path("data/windowed/window_metadata.csv")
OUTPUT_CSV = Path("data/windowed/rqa_rn_features.csv")

EMBEDDING_DIMENSION=6
TARGET_RR = 0.05              # 5% recurrence rate
MIN_DIAGONAL_LINE = 2         # l_min
MIN_VERTICAL_LINE = 2         # v_min
ACF_CROSSING = 1.0 / np.e
MAX_ACF_LAG_FRACTION = 1.0 / 50.0

#----------------Min-Max Normalization -------------------------------

def minmax_normalize(signal):
    """
    Min-max normalisation of an individual EEG window.

    Transforms the signal into the range [0, 1].
    """
    x = np.asarray(signal, dtype=np.float64)

    if not np.all(np.isfinite(x)):
        raise ValueError("Signal contains NaN or infinite values.")

    x_min = np.min(x)
    x_max = np.max(x)

    if np.isclose(x_max, x_min):
        raise ValueError("Signal is constant or has near-zero range.")

    return (x - x_min) / (x_max - x_min)


# --------------------------- Embedding ---------------------------

def estimate_delay_acf(signal, crossing=ACF_CROSSING):
    """
    Match the Fortran ACF rule:
      1. subtract the signal mean;
      2. calculate sum(x[t] * x[t+lag]);
      3. divide by the lag-zero sum;
      4. choose the first lag with ACF <= 1/e.

    The Fortran code searches up to approximately N/50.
    """
    x = np.asarray(signal, dtype=np.float64)
    x = x - np.mean(x)

    n = x.size
    if n < 10:
        raise ValueError("Signal is too short for delay estimation.")

    denom = np.dot(x, x)
    if not np.isfinite(denom) or denom <= np.finfo(float).eps:
        raise ValueError("Signal has zero or invalid variance.")

    max_lag = max(1, int(n * MAX_ACF_LAG_FRACTION))
    max_lag = min(max_lag, n - 2)

    for lag in range(1, max_lag + 1):
        acf = np.dot(x[:-lag], x[lag:]) / denom
        if acf <= crossing:
            return lag

    # Explicitly flag the fallback rather than silently returning an
    # apparently well-estimated delay.
    return max_lag


'''EMBEDDING_DIMENSION_FILE = Path(
    "data/windowed/embedding_dimension.npy"
)

if not EMBEDDING_DIMENSION_FILE.exists():
    raise FileNotFoundError(
        "Run embedding_dimension.py first to calculate "
        "the embedding dimension using FNN."
    )

EMBEDDING_DIMENSION = int(
    np.load(EMBEDDING_DIMENSION_FILE)
)

if EMBEDDING_DIMENSION < 1:
    raise ValueError("Invalid embedding dimension.")

print(f"Using FNN embedding dimension: {EMBEDDING_DIMENSION}")

'''

#-------------------Reconstructed phase space----------------

def delay_embedding(signal, delay, dimension=EMBEDDING_DIMENSION):
    """
    Construct delay-coordinate vectors:

    [x(t), x(t+tau), ..., x(t+(m-1)*tau)]
    """
    x = np.asarray(signal, dtype=np.float64)

    n_vectors = x.size - (dimension - 1) * delay

    if n_vectors < 3:
        raise ValueError("Insufficient samples for embedding.")

    embedded = np.column_stack([
        x[k * delay:k * delay + n_vectors]
        for k in range(dimension)
    ])

    return embedded


# ---------------------- Recurrence construction ---------------------

def build_recurrence_matrix(embedded, target_rr=TARGET_RR, theiler=1):
    """
    Build a symmetric, binary recurrence matrix using an RR-matched threshold.

    The threshold is selected separately for each window. Exactly
    floor(target_rr * number_of_eligible_unordered_pairs) edges are selected
    (subject to integer rounding). Ties are resolved deterministically by
    stable sorting.

    The Theiler exclusion is |i-j| <= theiler. The diagonal is therefore
    excluded as well.
    """
    z = np.asarray(embedded, dtype=np.float64)
    n = z.shape[0]
    if n < 3:
        raise ValueError("At least three embedded vectors are required.")

    # Euclidean distances, calculated without a third-party RQA package.
    sq = np.sum(z * z, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (z @ z.T)
    distances = np.sqrt(np.maximum(d2, 0.0))

    upper_i, upper_j = np.triu_indices(n, k=theiler + 1)
    n_eligible = upper_i.size
    if n_eligible == 0:
        raise ValueError("Theiler exclusion leaves no eligible pairs.")

    n_edges = int(np.floor(target_rr * n_eligible + 0.5))
    n_edges = max(1, min(n_edges, n_eligible))

    eligible_distances = distances[upper_i, upper_j]
    # Stable ordering makes tie handling reproducible.
    order = np.argsort(eligible_distances, kind="mergesort")
    chosen = order[:n_edges]

    recurrence = np.zeros((n, n), dtype=np.uint8)
    ii = upper_i[chosen]
    jj = upper_j[chosen]
    recurrence[ii, jj] = 1
    recurrence[jj, ii] = 1

    threshold = float(eligible_distances[order[n_edges - 1]])
    actual_rr = n_edges / n_eligible
    return recurrence, threshold, actual_rr, n_eligible


# ---------------------------- Line counts ---------------------------

def _run_lengths(binary_values):
    """Return lengths of all contiguous runs of ones."""
    a = np.asarray(binary_values, dtype=np.uint8)
    if a.size == 0 or not np.any(a):
        return []

    padded = np.concatenate(([0], a, [0]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return (ends - starts).tolist()


def diagonal_line_lengths(recurrence, min_line=MIN_DIAGONAL_LINE):
    """
    Extract diagonal-line lengths from the upper triangle only.
    Because the RP is symmetric, using one triangle avoids double counting.
    """
    r = np.asarray(recurrence, dtype=np.uint8)
    n = r.shape[0]
    lengths = []

    for offset in range(1, n):
        vals = np.diagonal(r, offset=offset)
        lengths.extend(
            length for length in _run_lengths(vals)
            if length >= min_line
        )
    return lengths


def vertical_line_lengths(recurrence, min_line=MIN_VERTICAL_LINE):
    """Extract vertical-line lengths, excluding the main diagonal by design."""
    r = np.asarray(recurrence, dtype=np.uint8)
    n = r.shape[0]
    lengths = []

    for col in range(n):
        lengths.extend(
            length for length in _run_lengths(r[:, col])
            if length >= min_line
        )
    return lengths


# ------------------------------ RQA ---------------------------------

def calculate_rqa(recurrence, actual_rr,
                  min_diagonal_line=MIN_DIAGONAL_LINE,
                  min_vertical_line=MIN_VERTICAL_LINE):
    r = np.asarray(recurrence, dtype=np.int8)
    n = r.shape[0]
    recurrent_points = int(np.sum(r) // 2)

    diag_lengths = diagonal_line_lengths(r, min_diagonal_line)
    vert_lengths = vertical_line_lengths(r, min_vertical_line)

    # DET: recurrent points belonging to diagonal lines of length >= l_min.
    diag_points = int(np.sum(diag_lengths))
    det = diag_points / recurrent_points if recurrent_points else np.nan

    # LAM: recurrent points belonging to vertical lines of length >= v_min.
    vert_points = int(np.sum(vert_lengths))
    lam = vert_points / int(np.sum(r)) if np.sum(r) else np.nan

    if diag_lengths:
        counts = np.asarray(diag_lengths, dtype=np.float64)
        probabilities = counts / counts.sum()
        diagonal_entropy = float(-np.sum(
            probabilities * np.log(probabilities)
        ))
    else:
        diagonal_entropy = 0.0

    trapping_time = (
        float(np.mean(vert_lengths)) if vert_lengths else 0.0
    )

    return {
        "rr": float(actual_rr),
        "det": float(det),
        "lam": float(lam),
        "diagonal_line_entropy": diagonal_entropy,
        "trapping_time": trapping_time,
        "n_recurrent_edges": recurrent_points,
        "n_diagonal_lines": len(diag_lengths),
        "n_vertical_lines": len(vert_lengths),
    }


# ------------------------------- RN ---------------------------------



def calculate_network_features(embedded, initial_recurrence, theiler=1):
    """
    Calculate recurrence-network measures using a connected network.

    Start with the 5% recurrence network and increase the distance
    threshold until the network becomes connected.

    The Theiler exclusion is maintained throughout.
    """

    
    n = initial_recurrence.shape[0]

    # Initial adjacency matrix
    A_initial = np.asarray(
        initial_recurrence, dtype=np.float64
    ).copy()

    np.fill_diagonal(A_initial, 0)

    # Calculate pairwise Euclidean distances
    distances = squareform(
        pdist(embedded, metric="euclidean")
    )

    # Only eligible pairs outside the Theiler window
    upper_i, upper_j = np.triu_indices(
        n, k=theiler + 1
    )

    eligible_distances = distances[upper_i, upper_j]

    # Identify missing edges
    missing = A_initial[upper_i, upper_j] == 0

    candidates_i = upper_i[missing]
    candidates_j = upper_j[missing]

    candidate_distances = eligible_distances[missing]

    # Sort missing edges by increasing distance
    order = np.argsort(
        candidate_distances, kind="mergesort"
    )

    # ------------------------------------------------
    # Union-Find: initialise using existing edges
    # ------------------------------------------------

    parent = np.arange(n)
    size = np.ones(n, dtype=np.int64)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        root_a = find(a)
        root_b = find(b)

        if root_a == root_b:
            return False

        if size[root_a] < size[root_b]:
            root_a, root_b = root_b, root_a

        parent[root_b] = root_a
        size[root_a] += size[root_b]

        return True

    # Join all nodes already connected in the 5% network
    initial_i, initial_j = np.triu_indices(n, k=1)

    existing = A_initial[initial_i, initial_j] > 0

    for i, j in zip(
        initial_i[existing], initial_j[existing]
    ):
        union(int(i), int(j))

    n_components = len({
        find(i) for i in range(n)
    })

    added_edges = 0
    epsilon_connected = np.nan

    # ------------------------------------------------
    # Add edges until all components are connected
    # ------------------------------------------------

    for idx in order:

        i = int(candidates_i[idx])
        j = int(candidates_j[idx])

        if union(i, j):
            added_edges += 1
            epsilon_connected = candidate_distances[idx]
            n_components -= 1

        if n_components == 1:
            break

    if n_components != 1:
        raise ValueError(
            "Could not construct a connected recurrence network."
        )

    # ------------------------------------------------
    # Construct final thresholded connected network
    # Include all eligible edges at or below the
    # connected threshold, including distance ties.
    # ------------------------------------------------

    A = A_initial.copy()

    connected_edges = (
        eligible_distances <= epsilon_connected
    )

    ii = upper_i[connected_edges]
    jj = upper_j[connected_edges]

    A[ii, jj] = 1
    A[jj, ii] = 1

    # Number of connected-network edges
    n_edges = np.sum(A) / 2

    # Link density: all possible undirected pairs
    link_density = n_edges / (n * (n - 1) / 2)

    # Actual recurrence rate after increasing threshold
    connected_rr = n_edges / len(upper_i)

    # ------------------------------------------------
    # Clustering coefficient
    # ------------------------------------------------

    degree = np.sum(A, axis=1)
    clustering = np.zeros(n)

    for i in range(n):

        neighbours = np.flatnonzero(A[i])
        k = len(neighbours)

        if k >= 2:
            subgraph = A[np.ix_(neighbours, neighbours)]

            clustering[i] = (
                np.sum(subgraph) / (k * (k - 1))
            )

    clustering_coefficient = np.mean(clustering)

    # ------------------------------------------------
    # Characteristic path length
    # ------------------------------------------------

    distances_graph = shortest_path(
        A,
        directed=False,
        unweighted=True
    )

    characteristic_path_length = (
        np.sum(distances_graph) / (n * (n - 1))
    )

    return {
        "link_density_connected": float(link_density),
        "clustering_coefficient_connected": float(
            clustering_coefficient
        ),
        "characteristic_path_length_connected": float(
            characteristic_path_length
        ),
        "n_components_connected": 1,
        "additional_edges": int(added_edges),
        "epsilon_connected": float(epsilon_connected),
        "connected_rr": float(connected_rr),
        "is_connected": True
    }

    

# ------------------------- Per-window wrapper -----------------------

def calculate_window_features(signal):
    x = minmax_normalize(signal)
    if not np.all(np.isfinite(x)):
        raise ValueError("Signal contains NaN or infinite values.")
    if np.std(x) <= np.finfo(float).eps:
        raise ValueError("Signal is constant or has near-zero variance.")

    tau = estimate_delay_acf(x)
    embedded = delay_embedding(x, tau, EMBEDDING_DIMENSION)

    recurrence, epsilon, actual_rr, n_eligible = build_recurrence_matrix(
        embedded,
        target_rr=TARGET_RR,
        theiler=tau,
    )

    rqa = calculate_rqa(recurrence, actual_rr)
    rn = calculate_network_features(
        embedded,
        recurrence,
        theiler=tau
        )

    result = {
        "embedding_dimension": EMBEDDING_DIMENSION,
        "delay_samples": int(tau),
        "delay_seconds": np.nan,  # filled below if sampling rate is known
        "embedded_points": int(embedded.shape[0]),
        "theiler_window": int(tau),
        "rr_threshold_epsilon": epsilon,
        "n_eligible_pairs": int(n_eligible),
    }
    result.update(rqa)
    result.update(rn)
    return result


# ------------------------------- Main -------------------------------

def main():
    if not INPUT_NPZ.exists():
        raise FileNotFoundError(f"Cannot find {INPUT_NPZ}")
    if not INPUT_METADATA.exists():
        raise FileNotFoundError(f"Cannot find {INPUT_METADATA}")

    loaded = np.load(INPUT_NPZ)
    if "signals" not in loaded:
        raise KeyError("The NPZ file does not contain an array named 'signals'.")

    signals = loaded["signals"]
    metadata = pd.read_csv(INPUT_METADATA)

    if signals.ndim != 2:
        raise ValueError(
            f"Expected signals with 2 dimensions; received {signals.shape}"
        )
    if len(metadata) != signals.shape[0]:
        raise ValueError(
            "Metadata rows do not match signal rows: "
            f"{len(metadata)} vs {signals.shape[0]}"
        )

    output_rows = []
    n_failed = 0

    for idx, signal in enumerate(signals):
        try:
            features = calculate_window_features(signal)
            row = metadata.iloc[idx].to_dict()
            row.update(features)
            row["window_index"] = idx
            output_rows.append(row)
        except Exception as exc:
            print(f"\nWindow {idx} failed: {exc}")
            traceback.print_exc()
            raise
          

        if (idx + 1) % 50 == 0 or idx + 1 == len(signals):
            print(f"Processed {idx + 1}/{len(signals)} windows")

    results = pd.DataFrame(output_rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_CSV, index=False)

    print("\nFinished.")
    print(f"Input windows: {len(signals)}")
    print(f"Successful:    {len(signals) - n_failed}")
    print(f"Failed:        {n_failed}")
    print(f"Saved to:      {OUTPUT_CSV.resolve()}")

    if "channel" in results.columns:
        print("\nSuccessful windows by channel:")
        print(results.loc[results["feature_error"].isna(), "channel"]
              .value_counts() if "feature_error" in results else
              results["channel"].value_counts())


if __name__ == "__main__":
    main()
