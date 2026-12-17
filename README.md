# CWRU Bearing Vibration Analyzer

A small, script-first Python project for exploring real Case Western Reserve University (CWRU) bearing vibration recordings. It reads MATLAB `.mat` files, reports time-domain features, plots waveforms and FFT spectra, and compares decision-tree classifiers.

## What is in this dataset?

The four links originally supplied (97–100) are **all healthy normal-baseline recordings**, not fault recordings. CWRU's official [normal baseline table](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) lists 0, 1, 2 and 3 HP, at approximately 1797, 1772, 1750 and 1730 RPM respectively. The user-supplied scanned reference report states that these normal recordings were acquired at 48 kHz, whereas the selected fault files were acquired at 12 kHz. The catalogue records the **acquisition** sampling rate for each file; the analysis pipeline uses an anti-aliased polyphase resampler to standardize all signals to 12 kHz before comparison or model feature extraction.

To support the requested comparisons and four labels using actual measurements, the project also downloads the matching **0.007-inch, 12 kHz Drive End** files from CWRU:

| Label | Files | Recording class |
|---|---|---|
| Healthy | 97–100 | Normal baseline |
| Inner Race Fault | 105–108 | 0.007-inch inner race |
| Ball Fault | 118–121 | 0.007-inch ball |
| Outer Race Fault | 130–133 | 0.007-inch outer race, 6:00 position |

These are real CWRU files, not generated signals. The label, load, reference RPM and source acquisition frequency for each file are recorded in `data/recordings.csv`. MATLAB RPM is read when present; source sampling frequency comes from the catalogue because it is not guaranteed to appear as a `.mat` variable. DE and FE channels are extracted when present and, when needed, filtered/resampled to 12 kHz for this analysis.

Official references: [CWRU download page](https://engineering.case.edu/bearingdatacenter/download-data-file), [normal baseline table](https://engineering.case.edu/bearingdatacenter/normal-baseline-data), [12 kHz DE fault table](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data).

## Setup

Python 3.10 or later is recommended.

```bash
cd CWRU-Bearing-Analyzer
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

The downloaded `.mat` files are intentionally not committed to this repository. From the project root, fetch the exact catalogue recordings from CWRU's public file URLs with:

```bash
bash scripts/download_data.sh
```

The script stores the files under `data/raw/` using the paths in `data/recordings.csv`. It uses only the official CWRU links listed in the tables above. The scanned reference PDF used while preparing the report is also not distributed in this repository; its filename and relevant page numbers are cited in `report.md`.

## Run

Run commands from this project directory:

```bash
python -m src.main analyze --no-plots
python -m src.main analyze
python -m src.main train --no-plots
python -m src.main predict path/to/unseen_recording.mat
python -m src.main report
```

`analyze` prints one row of DE time-domain statistics per recording and reports the strongest non-DC FFT bins. All signals are first represented at 12 kHz, including anti-aliased resampling of the 48 kHz healthy files. Without `--no-plots`, it displays the raw waveform, healthy/fault comparisons, RMS and kurtosis comparisons, FFT spectra and feature charts.

`train` extracts non-overlapping 0.25-second DE windows and compares a Decision Tree with a Random Forest. It first assigns **whole recording files** to train or test sets (stratified by label), then creates windows. This prevents adjacent windows from the same recording entering both sets. Every class needs at least two separate recordings; otherwise training stops with an explanation. The training command saves both models to `models/bearing_models.joblib`.

`predict` takes an unseen `.mat` file and prints the model's majority/average-window prediction. It does not know that file's verified ground truth. By default, the file is assumed to be 12 kHz; supply `--sampling-frequency 48000` for an unseen 48 kHz acquisition so it can be anti-aliased to the model's 12 kHz input. The score is not a probability that the real machine is healthy or faulty, and must not be used as a substitute for inspection.

`report` processes the actual recordings and creates `reports/CWRU_Bearing_Analysis_Report.pdf`, nine individual chart images under `reports/figures/`, a recording-level feature table (`recording_features.csv`), model metrics (`model_metrics.csv`), and the complete recording-level train/test split (`model_recording_split.csv`). The report includes measured waveform comparisons, RMS and kurtosis by load, FFT spectra, all nine time-domain features, classifier metrics, confusion matrices, and a findings/limitations summary. It uses the same fixed recording-level split as `train`; model scores are exploratory and not evidence of field generalization.

For a detailed internship write-up with the full recording table, methodology, discussion of the supplied scanned reference report, limitations, and all figures, see [`report.md`](report.md). [`internship_report.tex`](internship_report.tex) is a standalone LaTeX source that includes the project charts and complete feature table; compile it from this directory with a LaTeX installation.

For notebook exploration, open `notebooks/bearing_analysis.ipynb` after installing the requirements.

## Project layout

```text
data/
  raw/                     CWRU MATLAB recordings
  recordings.csv           Explicit labels and recording metadata
notebooks/
  bearing_analysis.ipynb
src/
  data_loader.py           MATLAB parsing and catalogue validation
  feature_extraction.py    Time-domain features and FFT peak extraction
  visualization.py         Waveform, comparison and confusion-matrix charts
  report.py                PDF report and figure/CSV export
  model.py                 Recording-level split, training and prediction
  main.py                  Command-line interface
requirements.txt
```

## Interpretation and limitations

- RMS, kurtosis and crest factor are useful signal descriptors, but none proves a fault on its own. Faults can create stronger impulsive vibration and alter spectral peaks; load, speed, sensor position and recording conditions also change the signal.
- FFT amplitudes are expressed in the dataset's acceleration unit (g); frequencies use the standardized 12 kHz analysis sampling rate. Original acquisition rates are preserved in report metadata.
- The test split holds out complete files, as required, but the CWRU files can share a test bearing across different load conditions. Consequently, scores measure performance on held-out recordings from this selected lab dataset, not guaranteed generalization to unseen bearing hardware or field machines.
- The model only supports classes actually present in the catalogue. It uses DE features for this 12 kHz Drive End experiment; it does not claim support for unrelated sensors or 48 kHz recordings without updating the sampling metadata.
