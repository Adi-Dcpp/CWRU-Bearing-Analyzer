"""Command-line entry point for the CWRU Bearing Vibration Analyzer."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import PROJECT_ROOT, load_catalog_record, read_manifest
from src.feature_extraction import calculate_statistical_features, dominant_frequencies
from src.model import (
    load_model_bundle,
    predict_recording,
    report_metrics,
    save_model_bundle,
    train_and_evaluate,
)
from src.report import generate_report
from src.visualization import (
    plot_feature_comparison,
    plot_fft,
    plot_healthy_faulty_comparison,
    plot_recording_metric,
    plot_waveform,
)


def _analysis_summary(records):
    """Calculate recording-level DE features and attach curated metadata."""
    rows = []
    for record in records.to_dict(orient="records"):
        loaded = load_catalog_record(record)
        if "DE" not in loaded["signals"]:
            raise ValueError(f"Drive End signal is missing from {record['filename']}.")
        row = {
            "filename": record["filename"],
            "label": record["label"],
            "load_hp": record["load_hp"],
            "rpm": loaded["rpm"] if loaded["rpm"] is not None else record["expected_rpm"],
            "source_sampling_frequency_hz": loaded["source_sampling_frequency_hz"],
            "sampling_frequency_hz": loaded["sampling_frequency_hz"],
        }
        row.update(calculate_statistical_features(loaded["signals"]["DE"]))
        rows.append(row)
    return pd.DataFrame(rows)


def run_analysis(manifest_path=None, show_plots=True):
    """Print actual-data features and optionally display the requested charts."""
    records = read_manifest(manifest_path)
    summary = _analysis_summary(records)
    columns = [
        "filename",
        "label",
        "load_hp",
        "rpm",
        "source_sampling_frequency_hz",
        "sampling_frequency_hz",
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
    print(summary[columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    if show_plots:
        representatives = {}
        for label in records["label"].unique():
            record = records.loc[records["label"] == label].iloc[0]
            loaded = load_catalog_record(record)
            representatives[label] = {**loaded, "label": label}

        plot_waveform(representatives["Healthy"])
        for label, recording in representatives.items():
            if label != "Healthy":
                plot_healthy_faulty_comparison(representatives["Healthy"], recording)
        plot_recording_metric(summary, "RMS", ylabel="RMS acceleration (g)")
        plot_recording_metric(summary, "Kurtosis")
        plot_fft(list(representatives.values()))
        plot_feature_comparison(summary)
        plt.show()

    dominant = {}
    for label in records["label"].unique():
        record = records.loc[records["label"] == label].iloc[0]
        loaded = load_catalog_record(record)
        dominant[label] = dominant_frequencies(
            loaded["signals"]["DE"], loaded["sampling_frequency_hz"]
        )
    for label, frequencies in dominant.items():
        print(f"\nStrongest non-DC DE FFT bins: {label}")
        print(frequencies.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description="Analyze CWRU bearing vibration recordings.")
    commands = parser.add_subparsers(dest="command", required=True)

    analyze = commands.add_parser("analyze", help="Print features and plot the catalogue.")
    analyze.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "recordings.csv")
    analyze.add_argument("--no-plots", action="store_true", help="Skip interactive plots.")

    train = commands.add_parser("train", help="Train and compare decision tree models.")
    train.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "recordings.csv")
    train.add_argument("--window-seconds", type=float, default=0.25)
    train.add_argument("--test-size", type=float, default=0.25)
    train.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "models" / "bearing_models.joblib",
    )
    train.add_argument("--no-plots", action="store_true", help="Skip confusion-matrix plots.")

    predict = commands.add_parser("predict", help="Predict a label for an unseen MAT recording.")
    predict.add_argument("recording", type=Path)
    predict.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "models" / "bearing_models.joblib",
    )
    predict.add_argument("--model", default="Random Forest")
    predict.add_argument("--sampling-frequency", type=float, default=None)

    report = commands.add_parser(
        "report",
        help="Generate a PDF report, charts and CSV outputs from the recordings.",
    )
    report.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "recordings.csv")
    report.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports")
    report.add_argument("--window-seconds", type=float, default=0.25)
    report.add_argument("--test-size", type=float, default=0.25)
    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "analyze":
        run_analysis(args.manifest, show_plots=not args.no_plots)
    elif args.command == "train":
        results, bundle, split = train_and_evaluate(
            args.manifest,
            window_seconds=args.window_seconds,
            test_size=args.test_size,
        )
        print(f"Training recordings: {', '.join(split['train_recordings'])}")
        print(f"Test recordings: {', '.join(split['test_recordings'])}")
        print(f"Window counts: train={split['train_windows']}, test={split['test_windows']}")
        report_metrics(results, bundle["labels"], show_plot=not args.no_plots)
        saved_path = save_model_bundle(bundle, args.model_path)
        print(f"Saved models to {saved_path}")
        if not args.no_plots:
            plt.show()
    elif args.command == "predict":
        bundle = load_model_bundle(args.model_path)
        result = predict_recording(
            bundle,
            args.recording,
            model_name=args.model,
            sampling_frequency_hz=args.sampling_frequency,
        )
        print(f"Predicted class: {result['prediction']}")
        print(
            f"Mean window score: {result['score']:.3f} "
            f"(not a guarantee of actual machine condition)"
        )
        print(f"Windows analyzed: {result['window_count']}")
        print(f"MAT-file RPM: {result['rpm'] or 'not available'}")
        print(f"Sampling frequency used: {result['sampling_frequency_hz']:.0f} Hz")
        print("Prediction is not verified ground truth; confirm with physical inspection.")
    else:
        report = generate_report(
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            window_seconds=args.window_seconds,
            test_size=args.test_size,
        )
        print(f"PDF report: {report['report_path']}")
        print(f"Recording features: {report['recording_features_path']}")
        print(f"Model metrics: {report['model_metrics_path']}")
        print(f"Recording split: {report['recording_split_path']}")
        print(f"Charts saved: {len(report['figure_paths'])} PNG files under {report['report_path'].parent / 'figures'}")
        print(report["metrics"].to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
