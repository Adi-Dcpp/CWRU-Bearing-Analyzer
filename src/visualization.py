"""Matplotlib/Seaborn charts for CWRU vibration data and model results."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay


sns.set_theme(style="whitegrid")


def plot_waveform(recording, channel="DE", duration_seconds=0.5):
    """Plot one channel in the time domain."""
    signal = recording["signals"][channel]
    fs = recording["sampling_frequency_hz"]
    count = min(signal.size, int(duration_seconds * fs))
    times = np.arange(count) / fs
    fig, axis = plt.subplots(figsize=(10, 4))
    axis.plot(times, signal[:count], linewidth=0.8)
    axis.set(title=f"{channel} vibration waveform", xlabel="Time (s)", ylabel="Acceleration (g)")
    fig.tight_layout()
    return fig


def plot_healthy_faulty_comparison(healthy, faulty, channel="DE", duration_seconds=0.08):
    """Overlay short healthy and faulty waveform segments."""
    fig, axis = plt.subplots(figsize=(10, 4))
    for recording, label in ((healthy, "Healthy"), (faulty, faulty["label"])):
        signal = recording["signals"][channel]
        fs = recording["sampling_frequency_hz"]
        count = min(signal.size, int(duration_seconds * fs))
        axis.plot(np.arange(count) / fs, signal[:count], linewidth=0.8, label=label)
    axis.set(
        title=f"Healthy vs faulty {channel} vibration",
        xlabel="Time (s)",
        ylabel="Acceleration (g)",
    )
    axis.legend()
    fig.tight_layout()
    return fig


def plot_recording_metric(summary, metric, ylabel=None):
    """Compare a time-domain metric across labelled recordings."""
    fig, axis = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=summary,
        x="label",
        y=metric,
        hue="load_hp",
        errorbar=None,
        ax=axis,
    )
    axis.set(
        title=f"{metric} by bearing condition and load",
        xlabel="Bearing condition",
        ylabel=ylabel or metric,
    )
    axis.tick_params(axis="x", rotation=15)
    axis.legend(title="Motor load (HP)")
    fig.tight_layout()
    return fig


def plot_fft(recordings, channel="DE", duration_seconds=1.0):
    """Plot one-sided amplitude spectra for selected recordings."""
    fig, axis = plt.subplots(figsize=(10, 5))
    for recording in recordings:
        signal = recording["signals"][channel]
        fs = recording["sampling_frequency_hz"]
        count = min(signal.size, max(2, int(duration_seconds * fs)))
        segment = signal[:count] - np.mean(signal[:count])
        window = np.hanning(count)
        amplitudes = np.abs(np.fft.rfft(segment * window))
        amplitudes *= 2.0 / max(float(np.sum(window)), np.finfo(float).eps)
        frequencies = np.fft.rfftfreq(count, d=1.0 / fs)
        axis.plot(frequencies, amplitudes, linewidth=0.8, label=recording["label"])
    axis.set(
        title=f"{channel} one-sided FFT amplitude spectrum",
        xlabel="Frequency (Hz)",
        ylabel="Amplitude (g)",
        xlim=(0, None),
    )
    axis.legend()
    fig.tight_layout()
    return fig


def plot_feature_comparison(summary):
    """Show comparable per-recording feature distributions in separate axes."""
    metrics = ["RMS", "Kurtosis", "Crest Factor"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 4))
    for axis, metric in zip(axes, metrics):
        sns.boxplot(data=summary, x="label", y=metric, ax=axis)
        axis.set(title=metric, xlabel="", ylabel=metric)
        axis.tick_params(axis="x", rotation=25)
    fig.suptitle("Time-domain feature comparison by condition")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, labels, title):
    """Plot a labelled confusion matrix for a classifier."""
    fig, axis = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=labels,
        display_labels=labels,
        cmap="Blues",
        colorbar=False,
        ax=axis,
    )
    axis.set_title(title)
    fig.tight_layout()
    return fig
