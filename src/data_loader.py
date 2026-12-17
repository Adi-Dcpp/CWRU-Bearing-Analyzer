"""Load CWRU MATLAB recordings and their explicitly curated labels."""

from pathlib import Path
import re
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABELS = ("Healthy", "Inner Race Fault", "Outer Race Fault", "Ball Fault")
MANIFEST_COLUMNS = {
    "filename",
    "label",
    "fault_type",
    "fault_size_in",
    "load_hp",
    "expected_rpm",
    "sampling_frequency_hz",
}
ANALYSIS_SAMPLING_FREQUENCY_HZ = 12_000.0


def read_manifest(manifest_path=None):
    """Read the recording catalogue and resolve each file relative to its CSV."""
    manifest_path = Path(manifest_path or PROJECT_ROOT / "data" / "recordings.csv")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Recording catalogue not found: {manifest_path}")

    records = pd.read_csv(manifest_path)
    missing_columns = MANIFEST_COLUMNS.difference(records.columns)
    if missing_columns:
        raise ValueError(
            "Recording catalogue is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if records.empty:
        raise ValueError(f"Recording catalogue is empty: {manifest_path}")
    if records["filename"].duplicated().any():
        raise ValueError("Each recording filename must appear only once in the catalogue.")
    if not records["label"].isin(LABELS).all():
        invalid = sorted(set(records.loc[~records["label"].isin(LABELS), "label"]))
        raise ValueError(f"Unsupported recording labels: {invalid}")

    records = records.copy()
    records["recording_id"] = records["filename"].map(lambda name: Path(name).stem)
    records["path"] = records["filename"].map(lambda name: manifest_path.parent / name)
    missing_files = [str(path) for path in records["path"] if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(
            "MATLAB recording files listed in the catalogue are missing: "
            + ", ".join(missing_files)
        )
    return records


def _scalar_from_mat(mat_data, key_pattern):
    """Return the first finite scalar matching a MATLAB variable-name pattern."""
    pattern = re.compile(key_pattern, re.IGNORECASE)
    for key, value in mat_data.items():
        if key.startswith("__") or not pattern.search(key):
            continue
        values = np.asarray(value).squeeze()
        if values.size == 1:
            scalar = float(values)
            if np.isfinite(scalar):
                return scalar
    return None


def load_mat_recording(path, sampling_frequency_hz=12_000):
    """Load DE/FE vectors and scalar metadata from a MATLAB v5 recording."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"MATLAB recording not found: {path}")
    if sampling_frequency_hz <= 0:
        raise ValueError("Sampling frequency must be a positive number.")

    mat_data = loadmat(path)
    signals = {}
    for key, value in mat_data.items():
        match = re.search(r"_(DE|FE)_time$", key, re.IGNORECASE)
        if not match:
            continue
        signal = np.asarray(value).squeeze()
        if signal.ndim != 1 or signal.size == 0:
            continue
        signal = signal.astype(np.float64, copy=False)
        if not np.isfinite(signal).all():
            raise ValueError(f"Signal {key} in {path.name} contains non-finite values.")
        signals[match.group(1).upper()] = signal

    if not signals:
        variable_names = [key for key in mat_data if not key.startswith("__")]
        raise ValueError(
            f"No one-dimensional DE_time or FE_time signal found in {path.name}. "
            f"MATLAB variables: {variable_names}"
        )

    rpm = _scalar_from_mat(mat_data, r"RPM")
    file_sampling_frequency = _scalar_from_mat(
        mat_data, r"(?:^|_)(?:FS|SAMPLE_RATE|SAMPLING_FREQUENCY)(?:_|$)"
    )
    fs = file_sampling_frequency or float(sampling_frequency_hz)
    return {
        "path": path,
        "signals": signals,
        "rpm": rpm,
        "sampling_frequency_hz": fs,
    }


def load_catalog_record(record):
    """Load a row and anti-alias it to the common 12 kHz analysis rate."""
    recording = load_mat_recording(
        record["path"],
        sampling_frequency_hz=float(record["sampling_frequency_hz"]),
    )
    return resample_recording(recording, ANALYSIS_SAMPLING_FREQUENCY_HZ)


def resample_recording(recording, target_sampling_frequency_hz):
    """Resample all channels with a polyphase anti-alias filter."""
    source_frequency = float(recording["sampling_frequency_hz"])
    target_frequency = float(target_sampling_frequency_hz)
    if source_frequency <= 0 or target_frequency <= 0:
        raise ValueError("Source and target sampling frequencies must be positive.")
    if target_frequency > source_frequency:
        raise ValueError("Upsampling is not supported for bearing analysis.")
    if np.isclose(source_frequency, target_frequency):
        return {
            **recording,
            "source_sampling_frequency_hz": source_frequency,
            "sampling_frequency_hz": target_frequency,
        }

    ratio = Fraction(target_frequency / source_frequency).limit_denominator(100_000)
    if not np.isclose(float(ratio), target_frequency / source_frequency):
        raise ValueError(
            f"Cannot represent sampling-rate ratio {target_frequency}/{source_frequency}."
        )
    signals = {
        channel: resample_poly(signal, ratio.numerator, ratio.denominator)
        for channel, signal in recording["signals"].items()
    }
    return {
        **recording,
        "signals": signals,
        "source_sampling_frequency_hz": source_frequency,
        "sampling_frequency_hz": target_frequency,
    }
