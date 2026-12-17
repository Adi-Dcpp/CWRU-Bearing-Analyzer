"""Generate a PDF report and reusable CSV/PNG results from CWRU recordings."""

from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import ConfusionMatrixDisplay

from src.data_loader import LABELS, load_catalog_record, read_manifest
from src.feature_extraction import FEATURE_COLUMNS, calculate_statistical_features
from src.model import train_and_evaluate


REPORT_FEATURES = [
    "filename",
    "label",
    "load_hp",
    "rpm",
    "source_sampling_frequency_hz",
    "sampling_frequency_hz",
    *FEATURE_COLUMNS,
]


def _recording_summary(records):
    """Calculate DE features for each real recording in the manifest."""
    rows = []
    for record in records.to_dict(orient="records"):
        loaded = load_catalog_record(record)
        if "DE" not in loaded["signals"]:
            raise ValueError(f"Drive End signal is missing from {record['filename']}.")
        row = {
            "filename": record["filename"],
            "label": record["label"],
            "load_hp": record["load_hp"],
            "rpm": (
                loaded["rpm"]
                if loaded["rpm"] is not None
                else record["expected_rpm"]
            ),
            "source_sampling_frequency_hz": loaded["source_sampling_frequency_hz"],
            "sampling_frequency_hz": loaded["sampling_frequency_hz"],
        }
        row.update(calculate_statistical_features(loaded["signals"]["DE"]))
        rows.append(row)
    return pd.DataFrame(rows, columns=REPORT_FEATURES)


def _recording_table(summary):
    columns = [
        "filename",
        "label",
        "load_hp",
        "rpm",
        "source_sampling_frequency_hz",
        "sampling_frequency_hz",
        "RMS",
        "Kurtosis",
        "Skewness",
        "Crest Factor",
    ]
    display = summary[columns].copy()
    display["filename"] = display["filename"].map(lambda name: Path(name).name)
    for column in ("RMS", "Kurtosis", "Skewness", "Crest Factor"):
        display[column] = display[column].map(lambda value: f"{value:.3f}")
    display["rpm"] = display["rpm"].map(lambda value: f"{value:.0f}")
    fig, axis = plt.subplots(figsize=(11.7, 8.3))
    axis.axis("off")
    axis.set_title("Recording-level DE features (acceleration in g)", fontsize=14, pad=18)
    table = axis.table(
        cellText=display.values,
        colLabels=display.columns,
        cellLoc="center",
        loc="center",
        colWidths=[0.1, 0.17, 0.06, 0.06, 0.11, 0.11, 0.08, 0.08, 0.08, 0.11],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1, 1.35)
    fig.tight_layout()
    return fig


def _waveform_figure(records):
    labels = [label for label in LABELS if label in set(records["label"])]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for axis, label in zip(axes.flat, labels):
        record = records.loc[
            (records["label"] == label) & (records["load_hp"] == 0)
        ].iloc[0]
        loaded = load_catalog_record(record)
        signal = loaded["signals"]["DE"]
        fs = loaded["sampling_frequency_hz"]
        count = min(signal.size, int(0.12 * fs))
        axis.plot(np.arange(count) / fs, signal[:count], linewidth=0.7)
        axis.set_title(f"{label} ({Path(record['filename']).name}, 0 HP)")
        axis.set_xlabel("Time (s)")
        axis.set_ylabel("Acceleration (g)")
    fig.suptitle("Representative raw DE waveforms at 0 HP", fontsize=15)
    fig.tight_layout()
    return fig


def _metric_figure(summary, metric, ylabel):
    fig, axis = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=summary,
        x="load_hp",
        y=metric,
        hue="label",
        hue_order=[label for label in LABELS if label in set(summary["label"])],
        errorbar=None,
        ax=axis,
    )
    axis.set(
        title=f"{metric} by bearing condition and motor load",
        xlabel="Motor load (HP)",
        ylabel=ylabel,
    )
    axis.legend(title="Catalogue condition")
    fig.tight_layout()
    return fig


def _fft_figure(records):
    fig, axis = plt.subplots(figsize=(10, 5))
    for label in LABELS:
        selected = records.loc[
            (records["label"] == label) & (records["load_hp"] == 0)
        ]
        if selected.empty:
            continue
        record = selected.iloc[0]
        loaded = load_catalog_record(record)
        signal = loaded["signals"]["DE"]
        fs = loaded["sampling_frequency_hz"]
        count = min(signal.size, int(fs))
        segment = signal[:count] - np.mean(signal[:count])
        window = np.hanning(count)
        amplitudes = np.abs(np.fft.rfft(segment * window))
        amplitudes *= 2.0 / max(float(np.sum(window)), np.finfo(float).eps)
        frequencies = np.fft.rfftfreq(count, d=1.0 / fs)
        axis.plot(frequencies, amplitudes, linewidth=0.8, label=label)
    axis.set(
        title="One-sided DE FFT spectra (0 HP, first 1 second)",
        xlabel="Frequency (Hz)",
        ylabel="Amplitude (g)",
        xlim=(0, 6000),
    )
    axis.legend()
    fig.tight_layout()
    return fig


def _feature_grid(summary):
    labels = [label for label in LABELS if label in set(summary["label"])]
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    for axis, feature in zip(axes.flat, FEATURE_COLUMNS):
        sns.boxplot(
            data=summary,
            x="label",
            y=feature,
            order=labels,
            color="#80b1d3",
            ax=axis,
        )
        axis.set_title(feature)
        axis.set_xlabel("")
        axis.tick_params(axis="x", rotation=25, labelsize=8)
    fig.suptitle("All time-domain features by catalogue condition", fontsize=15)
    fig.tight_layout()
    return fig


def _model_metrics_figure(metrics):
    long_metrics = metrics.melt(
        id_vars="Model",
        var_name="Metric",
        value_name="Score",
    )
    fig, axis = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=long_metrics,
        x="Metric",
        y="Score",
        hue="Model",
        errorbar=None,
        ax=axis,
    )
    axis.set(title="Held-out recording-window metrics", xlabel="", ylabel="Score")
    axis.set_ylim(0, 1.05)
    axis.tick_params(axis="x", rotation=15)
    axis.legend(title="Classifier")
    fig.tight_layout()
    return fig


def _confusion_matrix_figure(results, labels):
    fig, axes = plt.subplots(1, len(results), figsize=(12, 5))
    if len(results) == 1:
        axes = [axes]
    for axis, (name, result) in zip(axes, results.items()):
        ConfusionMatrixDisplay.from_predictions(
            result["y_true"],
            result["y_pred"],
            labels=labels,
            display_labels=labels,
            cmap="Blues",
            colorbar=False,
            ax=axis,
        )
        axis.set_title(f"{name}\nwindow-level confusion matrix")
        axis.tick_params(axis="x", rotation=35, labelsize=8)
        axis.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return fig


def _summary_page(summary, metrics, split):
    load_zero = summary.loc[summary["load_hp"] == 0].set_index("label")
    healthy_rms = float(load_zero.loc["Healthy", "RMS"])
    fault_rms = load_zero["RMS"].drop(index="Healthy", errors="ignore")
    largest_fault = fault_rms.idxmax()
    highest_rms = float(fault_rms.max())

    fig, axis = plt.subplots(figsize=(8.3, 11.7))
    axis.axis("off")
    axis.text(
        0.05,
        0.96,
        "CWRU Bearing Vibration Analysis",
        fontsize=22,
        fontweight="bold",
        va="top",
    )
    axis.text(
        0.05,
        0.915,
        "Measured recordings, signal comparisons, and a small baseline classifier evaluation",
        fontsize=10,
        va="top",
    )

    counts = summary.groupby("label").size().to_dict()
    text = [
        f"Recordings analyzed: {len(summary)} actual CWRU MATLAB files.",
        (
            "Sensor/processing: Drive End (DE); all analysis signals are at "
            "12,000 samples/second after anti-aliased resampling where required. "
            "Healthy originals were acquired at 48 kHz; selected fault originals "
            "at 12 kHz. Acceleration is in g."
        ),
        "Catalogue classes and file counts: "
        + "; ".join(f"{label}: {counts.get(label, 0)}" for label in LABELS if label in counts)
        + ".",
        "",
        "Key observations from this selected dataset",
        (
            f"Among the four 0 HP example recordings, {largest_fault} had the highest "
            f"RMS ({highest_rms:.3f} g), while the healthy recording measured "
            f"{healthy_rms:.3f} g."
        ),
        (
            "RMS and kurtosis values vary across conditions and load. These are "
            "descriptive measurements; a feature difference alone is not a diagnosis."
        ),
        (
            "The FFT charts show the strongest spectral content in the plotted "
            "representative recordings. Peaks are not asserted to be unique fault "
            "frequencies."
        ),
        "",
        "Classifier evaluation",
        (
            f"Complete recordings were assigned before windowing. Train recordings: "
            f"{len(split['train_recordings'])}; test recordings: "
            f"{len(split['test_recordings'])}. Windows: "
            f"{split['train_windows']} train and {split['test_windows']} test."
        ),
    ]
    for _, row in metrics.iterrows():
        text.append(
            f"{row['Model']}: accuracy {row['Accuracy']:.3f}, "
            f"macro precision {row['Precision (macro)']:.3f}, "
            f"macro recall {row['Recall (macro)']:.3f}, "
            f"macro F1 {row['F1-score (macro)']:.3f}."
        )
    text.extend(
        [
            "Test recording files: " + ", ".join(Path(name).name for name in split["test_recordings"]) + ".",
            "",
            "How to interpret these results",
            (
                "The test set contains only a few whole recordings (one per class in "
                "the default split), and windows from the same recording are "
                "correlated. The CWRU files can also share test hardware across "
                "loads. Perfect window scores, if observed, do not establish "
                "generalization to new bearings or field equipment."
            ),
            (
                "Catalogue labels are experimental ground truth for these files. "
                "Predictions on a new file are model estimates, not verified "
                "condition labels or a guarantee of machine health."
            ),
            "",
            "Source: CWRU Bearing Data Center, 12 kHz Drive End recordings. "
            "Fault recordings use 0.007-inch defects; outer-race faults are "
            "the 6:00 position. See README for official dataset links."
        ]
    )
    y = 0.86
    for index, line in enumerate(text):
        if not line:
            y -= 0.022
            continue
        heading = line in {
            "Key observations from this selected dataset",
            "Classifier evaluation",
            "How to interpret these results",
        }
        wrapped = textwrap.wrap(line, width=92) or [""]
        axis.text(
            0.05,
            y,
            "\n".join(wrapped),
            fontsize=10 if heading else 9,
            fontweight="bold" if heading else "normal",
            va="top",
            linespacing=1.4,
        )
        y -= 0.028 * len(wrapped) + (0.012 if heading else 0)
    fig.tight_layout()
    return fig


def _save_figure(fig, name, output_dir, pdf):
    image_path = output_dir / "figures" / f"{name}.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image_path, dpi=180, bbox_inches="tight")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    return image_path


def generate_report(
    manifest_path=None,
    output_dir=None,
    window_seconds=0.25,
    test_size=0.25,
):
    """Create a PDF, all report charts, and CSVs from the actual MAT recordings."""
    records = read_manifest(manifest_path)
    summary = _recording_summary(records)
    results, bundle, split = train_and_evaluate(
        manifest_path=manifest_path,
        window_seconds=window_seconds,
        test_size=test_size,
    )
    output_dir = Path(output_dir or Path.cwd() / "reports").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metric_rows = []
    for name, result in results.items():
        metric_rows.append(
            {
                "Model": name,
                "Accuracy": result["accuracy"],
                "Precision (macro)": result["precision"],
                "Recall (macro)": result["recall"],
                "F1-score (macro)": result["f1"],
            }
        )
    metrics = pd.DataFrame(metric_rows)
    summary.to_csv(output_dir / "recording_features.csv", index=False)
    metrics.to_csv(output_dir / "model_metrics.csv", index=False)
    pd.DataFrame(
        [
            {"split": "train", "filename": filename}
            for filename in split["train_recordings"]
        ]
        + [
            {"split": "test", "filename": filename}
            for filename in split["test_recordings"]
        ]
    ).to_csv(output_dir / "model_recording_split.csv", index=False)

    report_path = output_dir / "CWRU_Bearing_Analysis_Report.pdf"
    with PdfPages(report_path) as pdf:
        figures = [
            ("01_summary", _summary_page(summary, metrics, split)),
            ("02_recording_features", _recording_table(summary)),
            ("03_waveforms", _waveform_figure(records)),
            ("04_rms_by_load", _metric_figure(summary, "RMS", "RMS acceleration (g)")),
            ("05_kurtosis_by_load", _metric_figure(summary, "Kurtosis", "Kurtosis (unitless)")),
            ("06_fft_spectra", _fft_figure(records)),
            ("07_all_features", _feature_grid(summary)),
            ("08_model_metrics", _model_metrics_figure(metrics)),
            ("09_confusion_matrices", _confusion_matrix_figure(results, bundle["labels"])),
        ]
        figure_paths = [
            _save_figure(fig, name, output_dir, pdf) for name, fig in figures
        ]

    return {
        "report_path": report_path,
        "recording_features_path": output_dir / "recording_features.csv",
        "model_metrics_path": output_dir / "model_metrics.csv",
        "recording_split_path": output_dir / "model_recording_split.csv",
        "figure_paths": figure_paths,
        "metrics": metrics,
        "split": split,
    }
