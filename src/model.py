"""Recording-level model evaluation and prediction for vibration features."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import (
    load_catalog_record,
    load_mat_recording,
    read_manifest,
    resample_recording,
)
from src.feature_extraction import FEATURE_COLUMNS, extract_window_features
from src.visualization import plot_confusion_matrix


def split_recordings(records, test_size=0.25, random_state=42):
    """Split whole recording files by class before creating signal windows."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    train_parts = []
    test_parts = []
    for label, group in records.groupby("label", sort=True):
        group = group.sort_values("recording_id")
        recordings = group["recording_id"].unique()
        if len(recordings) < 2:
            raise ValueError(
                f"Class '{label}' has {len(recordings)} recording(s); at least two "
                "separate recordings per class are needed for a recording-level split."
            )
        shuffled = np.random.default_rng(random_state).permutation(recordings)
        test_count = max(1, int(round(len(shuffled) * test_size)))
        test_count = min(test_count, len(shuffled) - 1)
        test_ids = set(shuffled[:test_count])
        test_parts.append(group[group["recording_id"].isin(test_ids)])
        train_parts.append(group[~group["recording_id"].isin(test_ids)])

    return (
        pd.concat(train_parts).sort_values("recording_id").reset_index(drop=True),
        pd.concat(test_parts).sort_values("recording_id").reset_index(drop=True),
    )


def _make_window_table(records, window_seconds):
    """Load each assigned recording and only then extract its DE windows."""
    tables = []
    for record in records.to_dict(orient="records"):
        loaded = load_catalog_record(record)
        if "DE" not in loaded["signals"]:
            raise ValueError(f"Drive End signal is missing from {record['filename']}.")
        windows = extract_window_features(
            loaded["signals"]["DE"],
            loaded["sampling_frequency_hz"],
            window_seconds=window_seconds,
        )
        windows["label"] = record["label"]
        windows["recording_id"] = record["recording_id"]
        tables.append(windows)
    if not tables:
        raise ValueError("No feature windows could be generated.")
    return pd.concat(tables, ignore_index=True)


def train_and_evaluate(
    manifest_path=None,
    window_seconds=0.25,
    test_size=0.25,
    random_state=42,
):
    """Compare tree models using windows from disjoint training/test recordings."""
    records = read_manifest(manifest_path)
    train_records, test_records = split_recordings(
        records, test_size=test_size, random_state=random_state
    )
    train_windows = _make_window_table(train_records, window_seconds)
    test_windows = _make_window_table(test_records, window_seconds)
    x_train = train_windows[FEATURE_COLUMNS]
    y_train = train_windows["label"]
    x_test = test_windows[FEATURE_COLUMNS]
    y_test = test_windows["label"]
    labels = sorted(records["label"].unique())

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }
    results = {}
    for name, estimator in models.items():
        estimator.fit(x_train, y_train)
        predictions = estimator.predict(x_test)
        results[name] = {
            "model": estimator,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, average="macro", zero_division=0),
            "recall": recall_score(y_test, predictions, average="macro", zero_division=0),
            "f1": f1_score(y_test, predictions, average="macro", zero_division=0),
            "y_true": y_test.to_numpy(),
            "y_pred": predictions,
        }

    bundle = {
        "models": {name: result["model"] for name, result in results.items()},
        "feature_columns": FEATURE_COLUMNS,
        "window_seconds": window_seconds,
        "sampling_frequency_hz": 12_000.0,
        "labels": labels,
    }
    split = {
        "train_recordings": train_records["filename"].tolist(),
        "test_recordings": test_records["filename"].tolist(),
        "train_windows": len(train_windows),
        "test_windows": len(test_windows),
    }
    return results, bundle, split


def predict_recording(bundle, path, model_name="Random Forest", sampling_frequency_hz=None):
    """Predict an unseen recording; averaged window scores are not a diagnosis."""
    models = bundle.get("models", {})
    if model_name not in models:
        raise ValueError(
            f"Unknown model '{model_name}'. Available models: {', '.join(models)}"
        )
    fs = sampling_frequency_hz or bundle["sampling_frequency_hz"]
    recording = resample_recording(
        load_mat_recording(path, sampling_frequency_hz=fs),
        bundle["sampling_frequency_hz"],
    )
    if "DE" not in recording["signals"]:
        raise ValueError(f"Drive End signal is missing from {Path(path).name}.")
    windows = extract_window_features(
        recording["signals"]["DE"],
        recording["sampling_frequency_hz"],
        window_seconds=bundle["window_seconds"],
    )
    features = windows[bundle["feature_columns"]]
    estimator = models[model_name]
    if hasattr(estimator, "predict_proba"):
        mean_scores = estimator.predict_proba(features).mean(axis=0)
        prediction = estimator.classes_[int(np.argmax(mean_scores))]
        score = float(np.max(mean_scores))
    else:
        votes = pd.Series(estimator.predict(features)).value_counts()
        prediction = votes.index[0]
        score = float(votes.iloc[0] / len(features))
    return {
        "prediction": str(prediction),
        "score": score,
        "rpm": recording["rpm"],
        "sampling_frequency_hz": recording["sampling_frequency_hz"],
        "window_count": len(windows),
    }


def save_model_bundle(bundle, path):
    """Persist the trained models and the metadata needed for inference."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_model_bundle(path):
    """Load a previously saved model bundle."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Saved model not found: {path}")
    return joblib.load(path)


def report_metrics(results, labels, show_plot=True):
    """Print test metrics and optionally display both confusion matrices."""
    metrics = []
    for name, result in results.items():
        metrics.append(
            {
                "Model": name,
                "Accuracy": result["accuracy"],
                "Precision (macro)": result["precision"],
                "Recall (macro)": result["recall"],
                "F1-score (macro)": result["f1"],
            }
        )
        if show_plot:
            plot_confusion_matrix(
                result["y_true"],
                result["y_pred"],
                labels,
                f"{name} confusion matrix",
            )
    print(pd.DataFrame(metrics).to_string(index=False, float_format=lambda value: f"{value:.3f}"))
