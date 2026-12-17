"""Time-domain statistics and window features for vibration signals."""

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


FEATURE_COLUMNS = [
    "Mean",
    "RMS",
    "Standard Deviation",
    "Maximum Amplitude",
    "Minimum Amplitude",
    "Peak-to-Peak Amplitude",
    "Kurtosis",
    "Skewness",
    "Crest Factor",
]


def calculate_statistical_features(signal):
    """Calculate standard time-domain features for a single signal segment."""
    values = np.asarray(signal, dtype=np.float64).reshape(-1)
    if values.size < 4:
        raise ValueError("At least four signal samples are required.")
    if not np.isfinite(values).all():
        raise ValueError("Signal contains non-finite values.")

    rms = float(np.sqrt(np.mean(np.square(values))))
    return {
        "Mean": float(np.mean(values)),
        "RMS": rms,
        "Standard Deviation": float(np.std(values)),
        "Maximum Amplitude": float(np.max(values)),
        "Minimum Amplitude": float(np.min(values)),
        "Peak-to-Peak Amplitude": float(np.ptp(values)),
        "Kurtosis": float(kurtosis(values, fisher=True, bias=False)),
        "Skewness": float(skew(values, bias=False)),
        "Crest Factor": float(np.max(np.abs(values)) / rms) if rms else 0.0,
    }


def extract_window_features(
    signal,
    sampling_frequency_hz,
    window_seconds=0.25,
    step_seconds=None,
):
    """Extract non-overlapping (or stepped) feature windows from one recording."""
    if sampling_frequency_hz <= 0 or window_seconds <= 0:
        raise ValueError("Sampling frequency and window duration must be positive.")
    step_seconds = window_seconds if step_seconds is None else step_seconds
    if step_seconds <= 0:
        raise ValueError("Window step must be positive.")

    values = np.asarray(signal, dtype=np.float64).reshape(-1)
    window_size = int(round(window_seconds * sampling_frequency_hz))
    step_size = int(round(step_seconds * sampling_frequency_hz))
    if window_size < 4 or step_size < 1:
        raise ValueError("Window duration is too short for the selected sampling rate.")
    if values.size < window_size:
        raise ValueError(
            f"Recording has {values.size} samples; a window needs {window_size}."
        )

    rows = []
    for start in range(0, values.size - window_size + 1, step_size):
        features = calculate_statistical_features(values[start : start + window_size])
        features["window_start_seconds"] = start / sampling_frequency_hz
        rows.append(features)
    return pd.DataFrame(rows)


def dominant_frequencies(signal, sampling_frequency_hz, count=5):
    """Return the strongest non-DC FFT bins as frequency/amplitude pairs."""
    values = np.asarray(signal, dtype=np.float64).reshape(-1)
    if values.size < 2:
        raise ValueError("At least two signal samples are required for an FFT.")
    if sampling_frequency_hz <= 0 or count < 1:
        raise ValueError("Sampling frequency and frequency count must be positive.")

    values = values - np.mean(values)
    window = np.hanning(values.size)
    spectrum = np.abs(np.fft.rfft(values * window))
    spectrum *= 2.0 / max(float(np.sum(window)), np.finfo(float).eps)
    frequencies = np.fft.rfftfreq(values.size, d=1.0 / sampling_frequency_hz)
    if spectrum.size:
        spectrum[0] = 0.0
    candidates = np.argsort(spectrum[1:])[::-1][:count] + 1
    return pd.DataFrame(
        {
            "Frequency (Hz)": frequencies[candidates],
            "Amplitude (g)": spectrum[candidates],
        }
    ).reset_index(drop=True)
