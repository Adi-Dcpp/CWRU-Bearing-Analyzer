# Internship Project Report

## CWRU Bearing Vibration Analysis and Baseline Fault Classification

**Project:** CWRU Bearing Vibration Analyzer  
**Project type:** Academic / internship engineering analysis  
**Dataset:** Case Western Reserve University (CWRU) Bearing Data Center, Drive-End vibration recordings  
**Analysis period:** December 2026  
**Primary deliverables:** reproducible Python scripts, a Jupyter notebook, a generated PDF with charts, CSV measurement tables, and this report

> **Scope and integrity statement.** This project analyzes publicly available CWRU laboratory vibration recordings. It does not report a new physical experiment performed by the intern, a diagnosis of a field machine, or newly measured hardware. The signals in the `.mat` files are CWRU measurements; the feature values and model scores below are calculations from those files. Findings transcribed from the user-supplied scanned PDF are identified separately as reference-document results and are not represented as results from this project.

---

## Abstract

This project develops a small, reproducible Python workflow for bearing vibration analysis using real CWRU MATLAB recordings. The supplied files 97–100 are healthy baseline signals; because they do not contain faults, twelve additional 0.007-inch Drive-End (DE) recordings were selected from CWRU's 12 kHz fault catalogue to provide inner-race, rolling-element (ball), and outer-race examples. The resulting working dataset contains 16 recordings: four per condition, spanning motor loads from 0 to 3 HP.

An important preprocessing correction was made after examining the supplied scanned reference report: the selected normal recordings were acquired at 48 kHz, while the selected fault recordings were acquired at 12 kHz. The analysis therefore preserves each source acquisition rate in the data catalogue and applies anti-aliased polyphase resampling to standardize all signals at 12 kHz before calculating features, plotting spectra, or making model windows. DE and Fan-End (FE) channels are read when present; the quantitative results and classifiers in this report use DE.

For each complete recording, nine time-domain statistics were calculated. The mean DE RMS values were 0.0622 g for healthy recordings, 0.1448 g for ball-fault recordings, 0.2994 g for inner-race-fault recordings, and 0.6030 g for outer-race-fault recordings. At 0 HP, the healthy example had RMS 0.0718 g; the corresponding inner-race, ball, and outer-race examples had RMS 0.2915 g, 0.1392 g, and 0.6695 g. These are descriptive values from four chosen classes and loads, not universal diagnostic thresholds.

For a basic classification exercise, each file was split into non-overlapping 0.25-second windows after whole recordings had been assigned to training or test sets. The default split contains 12 training recordings (460 windows) and four held-out recordings (160 windows, 40 per class). A Decision Tree and a 200-tree Random Forest each achieved 1.000 accuracy, macro-precision, macro-recall, and macro-F1 on these 160 test windows. Their confusion matrices are diagonal for this one split. This is a preliminary result: the test contains only one complete recording per class, and the 40 windows from a test file are correlated. It is not evidence that the models will achieve the same performance on new bearings, operating conditions, or industrial machines.

The report includes the full per-recording feature table, nine generated charts, an explicit train/test file list, discussion of the scanned reference report's different and larger experiment, limitations, and commands for reproducing the analysis.

---

## 1. Project context

### 1.1 Engineering motivation

Rolling-element bearings support rotating shafts and are common in motors, pumps, fans, gearboxes, and other machinery. Local defects can produce repeated impacts as a rolling element passes a damaged raceway or as a defect on a rolling element contacts the raceways. An accelerometer can capture vibration associated with these impacts. Time-domain statistics and frequency-domain spectra are useful for describing the signal and developing condition-monitoring methods.

This project is intentionally a small educational baseline. It demonstrates how to:

1. read MATLAB recordings and identify their channels and metadata;
2. normalize acquisition rates before comparing signals;
3. calculate interpretable statistical features;
4. visualize signals and spectra;
5. compare two simple classifiers without placing windows from the same recording in both train and test sets; and
6. distinguish a model output from verified condition labels.

The project does **not** implement bearing design calculations, envelope demodulation, order tracking, an alarm system, remaining-useful-life prediction, or field deployment.

### 1.2 Objectives

- Use the actual CWRU `.mat` data rather than synthetic signals.
- Compare healthy recordings with selected seeded Drive-End faults.
- Report basic statistical features in engineering units where available.
- Display waveform, feature, and FFT comparisons.
- Train and compare a Decision Tree and Random Forest baseline.
- prevent direct window-level leakage by splitting complete recording files first.
- Provide reusable outputs and understandable scripts.

### 1.3 Questions addressed

1. How do the selected healthy and seeded-fault recordings differ in their DE time-domain statistics?
2. What spectral peaks appear in representative recordings at the analysis sampling rate?
3. Can the selected statistical features separate the four catalogue labels on one held-out-recording split?
4. What can and cannot be concluded from this small experiment?

---

## 2. Data sources and experimental scope

### 2.1 CWRU source files

The user initially supplied links to `97.mat`, `98.mat`, `99.mat`, and `100.mat`. CWRU classifies these as normal baseline files at 0, 1, 2, and 3 HP, respectively. All four are therefore healthy examples; the initial four files alone cannot support a healthy-versus-faulty comparison or a four-class classifier.

To supply the requested fault classes using measured CWRU signals, the working catalogue also includes CWRU's 0.007-inch Drive-End files:

| Catalogue condition | Defect location / size | CWRU files | Count |
|---|---|---:|---:|
| Healthy | Normal baseline | 97–100 | 4 |
| Inner Race Fault | Inner race, 0.007 in | 105–108 | 4 |
| Ball Fault | Rolling element (ball), 0.007 in | 118–121 | 4 |
| Outer Race Fault | Outer race at 6:00, 0.007 in | 130–133 | 4 |
| **Total** | Four catalogue conditions; loads 0–3 HP | — | **16** |

These are seeded lab faults from CWRU's catalogue. “Ball Fault” here means the rolling-element defect category in the CWRU file list. The outer-race class is specifically the 6:00 position (the load-zone position), not every CWRU outer-race orientation.

### 2.2 Recording conditions

Each class has one selected recording at each motor load (0, 1, 2, and 3 HP). The official table gives approximate shaft speeds of 1797, 1772, 1750, and 1730 RPM. RPM values read from the individual `.mat` files are used in the results table where available; measured file values may differ slightly from the catalogue's approximate value.

| Load | Approximate CWRU RPM | Healthy file | Inner race | Ball | Outer race |
|---:|---:|---|---|---|---|
| 0 HP | 1797 | 97 | 105 | 118 | 130 |
| 1 HP | 1772 | 98 | 106 | 119 | 131 |
| 2 HP | 1750 | 99 | 107 | 120 | 132 |
| 3 HP | 1730 | 100 | 108 | 121 | 133 |

### 2.3 Sampling rate and essential correction

The supplied scanned reference report states that the normal recordings were acquired at 48 kHz and the fault recordings at 12 kHz, and describes reducing normal data to 12 kHz with an anti-aliasing filter before comparison (provided scanned report, PDF pp. 16–17). The current source acquisition rate is therefore **not** the same as the analysis rate:

| Signal group | Source acquisition rate in catalogue | Analysis rate |
|---|---:|---:|
| Healthy recordings 97–100 | 48,000 samples/s | 12,000 samples/s |
| Selected fault recordings | 12,000 samples/s | 12,000 samples/s |

The Python loader reads the catalogue's source frequency. For the 48 kHz normal signals, `scipy.signal.resample_poly` applies polyphase low-pass filtering while decimating by four. Fault recordings already at 12 kHz are left at that rate. The output of `load_catalog_record` is consequently standardized to 12 kHz for both feature extraction and FFT plotting. The source rate is retained separately in the report CSV.

**Why it matters:** assigning 12 kHz to an original 48 kHz signal without resampling would misinterpret time and frequency axes. It would also make comparisons with the 12 kHz fault signals invalid. An earlier generated project report used that incorrect assumption. That version is superseded; all values in this report and the current `reports/` outputs were regenerated after recording the healthy source rate as 48 kHz and resampling to 12 kHz.

### 2.4 Dataset provenance and labels

The CWRU file labels, defect size, outer-race position, and load are set in `data/recordings.csv` using the CWRU download tables. They are dataset labels, not labels inferred by the classifier. The MATLAB loader extracts DE and FE time series (when available) and reads scalar RPM values where present. The manifest provides sampling rates because a sampling-rate scalar is not guaranteed in every file.

---

## 3. Software and reproducibility

### 3.1 Tools

- Python 3.12.3 project environment
- NumPy, Pandas, SciPy (`scipy.io.loadmat`, `scipy.signal.resample_poly`, FFT and statistical functions)
- Matplotlib and Seaborn
- scikit-learn
- joblib for model persistence
- Jupyter Notebook

Exact minimum dependencies are listed in `requirements.txt`; environment setup and command examples are in `README.md`.

### 3.2 Project files

```text
CWRU-Bearing-Analyzer/
├── data/
│   ├── raw/                         downloaded CWRU .mat recordings
│   └── recordings.csv               labels, loads, RPM references, source sample rates
├── notebooks/
│   └── bearing_analysis.ipynb       small interactive loader/features walkthrough
├── src/
│   ├── data_loader.py               MATLAB parsing, validation, resampling
│   ├── feature_extraction.py        statistics, windows, dominant FFT bins
│   ├── visualization.py             analysis plots and confusion matrices
│   ├── model.py                     file-level split, model fit, metrics, prediction
│   ├── report.py                    PDF, nine charts and CSV exports
│   └── main.py                      command-line interface
├── reports/
│   ├── CWRU_Bearing_Analysis_Report.pdf
│   ├── recording_features.csv
│   ├── model_metrics.csv
│   ├── model_recording_split.csv
│   └── figures/                     nine PNG charts
├── report.md                        this detailed report
└── internship_report.tex            LaTeX source for a typeset report
```

### 3.3 Reproduction commands

From the project directory on Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.main analyze --no-plots
python -m src.main train --no-plots
python -m src.main report
python -m src.main predict data/raw/108.mat
```

The `report` command regenerates the project's shorter, chart-rich PDF and its CSV/PNG outputs. This Markdown report and `internship_report.tex` are the longer internship write-up sources. Model split and results are deterministic for the current catalogue and random seed (42).

---

## 4. Signal processing and feature definitions

### 4.1 Loading and validation

`src/data_loader.py` uses `scipy.io.loadmat` to parse MATLAB v5 files. It looks for one-dimensional variables ending in `_DE_time` or `_FE_time`, squeezes MATLAB column arrays into one-dimensional NumPy arrays, converts them to floating point, and reports a clear error if channels are missing, malformed, or contain non-finite samples. RPM is read from scalar MATLAB variables containing `RPM` when available.

For the catalogue analysis, both available channels are normalized to 12 kHz, but the reported features and trained models use the DE channel. No missing signal is filled with random data or a success-shaped placeholder.

### 4.2 Time-domain feature calculations

Let \(x_1,\ldots,x_N\) be a finite signal window in acceleration \(g\). The report calculates:

| Feature | Definition | Unit / interpretation |
|---|---|---|
| Mean | \(\bar{x}=\frac{1}{N}\sum_i x_i\) | \(g\); offset / bias |
| RMS | \(\sqrt{\frac{1}{N}\sum_i x_i^2}\) | \(g\); signal magnitude |
| Standard deviation | \(\sqrt{\frac{1}{N}\sum_i(x_i-\bar{x})^2}\) | \(g\); uses population normalization |
| Maximum amplitude | \(\max_i x_i\) | \(g\); largest positive sample |
| Minimum amplitude | \(\min_i x_i\) | \(g\); most negative sample |
| Peak-to-peak | \(\max_i x_i-\min_i x_i\) | \(g\); total observed range |
| Kurtosis | Fisher excess kurtosis, corrected for finite-sample bias | dimensionless; Gaussian reference is approximately 0 |
| Skewness | bias-corrected third standardized moment | dimensionless; asymmetry |
| Crest factor | \(\max_i|x_i|/\mathrm{RMS}\) | dimensionless; peak relative to RMS |

Kurtosis in this project is the **excess** definition (`fisher=True`), so the Gaussian reference value is zero rather than three. These numbers characterize the supplied signal and are not direct estimates of remaining life or a standalone fault alarm.

### 4.3 FFT

The command-line analysis reports the top five non-DC FFT bins using the actual analysis sampling frequency (12 kHz). The report's four-condition FFT comparison uses representative 0 HP recordings and the first one second from each DE signal. It removes the segment mean, applies a Hann window, computes a one-sided real FFT, and normalizes amplitude by the Hann-window sum. The plotted frequency interval is 0–6 kHz, consistent with the Nyquist limit at 12 kHz. For a one-second segment the bin spacing is 1 Hz.

The plotted largest peaks are signal components from these specific recordings. They should not automatically be called BPFI, BPFO, or BSF: validating a bearing defect frequency requires bearing geometry, rotational speed, adequate spectral resolution, and careful consideration of harmonics and resonances. The figures in this project are basic FFT magnitude spectra, not envelope spectra.

### 4.4 Window features for machine learning

For classification, each already assigned recording is segmented into consecutive, non-overlapping windows of 0.25 seconds. At 12 kHz, one window contains 3,000 samples. Nine features from Section 4.2 are calculated for each window. The window start time is metadata and is not included as a classifier input.

---

## 5. Descriptive results from the selected recordings

### 5.1 Per-condition feature summary

Each mean and standard deviation below is across the **four complete recordings** in that catalogue class, one at each load. “SD” in this table is the between-recording standard deviation, not the within-recording feature called Standard Deviation in the feature table.

| Catalogue class | Mean RMS (g) | Between-recording SD of RMS (g) | Mean kurtosis (excess) | Mean crest factor |
|---|---:|---:|---:|---:|
| Healthy | 0.0622 | 0.0067 | -0.0525 | 4.4586 |
| Ball Fault | 0.1448 | 0.0070 | -0.0826 | 4.4747 |
| Inner Race Fault | 0.2994 | 0.0101 | 2.4484 | 5.5417 |
| Outer Race Fault | 0.6030 | 0.0452 | 4.7653 | 5.4238 |

The average RMS ordering in this selected set is Healthy < Ball Fault < Inner Race Fault < Outer Race Fault. The four-recording class averages are descriptive; they are not population estimates. The larger outer-race RMS spread is strongly influenced by the 0 HP example.

### 5.2 Same-load comparison at 0 HP

Comparing the 0 HP files reduces the direct load difference, although the recordings still represent separate CWRU tests and can vary for other reasons.

| Class | File | RPM read from file | RMS (g) | RMS relative to healthy | Excess kurtosis | Crest factor |
|---|---|---:|---:|---:|---:|---:|
| Healthy | 97 | 1796 | 0.0718 | 1.00× | -0.2163 | 3.9309 |
| Inner Race Fault | 105 | 1797 | 0.2915 | 4.06× | 2.3960 | 5.9653 |
| Ball Fault | 118 | 1796 | 0.1392 | 1.94× | -0.0152 | 4.3597 |
| Outer Race Fault | 130 | 1796 | 0.6695 | 9.33× | 4.6497 | 5.4225 |

In these four files, the outer-race example has the largest RMS and excess kurtosis; the ball-fault example's kurtosis is near zero, despite an RMS above the healthy example. This illustrates why one feature alone is not a robust universal diagnostic rule. It also indicates why both signal statistics and operating context should be considered.

### 5.3 Full per-recording table

The following values are calculated on the full DE recording after standardizing it to 12 kHz. Acquisition and analysis rates are shown separately. Amplitude-valued fields are in \(g\); kurtosis, skewness, and crest factor are dimensionless. Values are rounded for readability; `reports/recording_features.csv` contains the unrounded calculation output.

| File | Condition | HP | RPM | Acq. Hz | Analysis Hz | Mean | RMS | Std. dev. | Max | Min | Pk–Pk | Kurtosis | Skewness | Crest |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 97 | Healthy | 0 | 1796 | 48000 | 12000 | 0.0126 | 0.0718 | 0.0707 | 0.2821 | -0.2640 | 0.5461 | -0.2163 | 0.0143 | 3.9309 |
| 98 | Healthy | 1 | 1772 | 48000 | 12000 | 0.0126 | 0.0616 | 0.0603 | 0.2556 | -0.2822 | 0.5379 | -0.0242 | 0.0277 | 4.5825 |
| 99 | Healthy | 2 | 1750 | 48000 | 12000 | 0.0123 | 0.0573 | 0.0560 | 0.2406 | -0.2630 | 0.5036 | -0.0213 | 0.0190 | 4.5858 |
| 100 | Healthy | 3 | 1725 | 48000 | 12000 | 0.0125 | 0.0579 | 0.0566 | 0.2743 | -0.2472 | 0.5215 | 0.0520 | 0.0294 | 4.7352 |
| 105 | Inner Race | 0 | 1797 | 12000 | 12000 | 0.0134 | 0.2915 | 0.2912 | 1.7390 | -1.3799 | 3.1189 | 2.3960 | 0.1640 | 5.9653 |
| 106 | Inner Race | 1 | 1772 | 12000 | 12000 | 0.0058 | 0.2929 | 0.2928 | 1.5808 | -1.4030 | 2.9838 | 2.5424 | 0.1304 | 5.3973 |
| 107 | Inner Race | 2 | 1748 | 12000 | 12000 | 0.0046 | 0.2995 | 0.2995 | 1.6396 | -1.4255 | 3.0652 | 2.5639 | 0.0904 | 5.4743 |
| 108 | Inner Race | 3 | 1721 | 12000 | 12000 | 0.0047 | 0.3136 | 0.3136 | 1.6715 | -1.5355 | 3.2070 | 2.2912 | -0.0132 | 5.3298 |
| 118 | Ball | 0 | 1796 | 12000 | 12000 | 0.0126 | 0.1392 | 0.1387 | 0.6039 | -0.6070 | 1.2110 | -0.0152 | -0.0089 | 4.3597 |
| 119 | Ball | 1 | 1772 | 12000 | 12000 | 0.0039 | 0.1391 | 0.1390 | 0.6397 | -0.6596 | 1.2993 | -0.0362 | 0.0075 | 4.7433 |
| 120 | Ball | 2 | 1748 | 12000 | 12000 | 0.0046 | 0.1473 | 0.1472 | 0.6046 | -0.5667 | 1.1713 | -0.1685 | 0.0271 | 4.1058 |
| 121 | Ball | 3 | 1722 | 12000 | 12000 | 0.0042 | 0.1536 | 0.1536 | 0.6715 | -0.7206 | 1.3921 | -0.1102 | 0.0204 | 4.6901 |
| 130 | Outer Race | 0 | 1796 | 12000 | 12000 | 0.0232 | 0.6695 | 0.6691 | 3.6304 | -3.4087 | 7.0391 | 4.6497 | 0.0569 | 5.4225 |
| 131 | Outer Race | 1 | 1773 | 12000 | 12000 | 0.0041 | 0.5919 | 0.5919 | 3.1123 | -3.0120 | 6.1242 | 4.5952 | 0.0334 | 5.2577 |
| 132 | Outer Race | 2 | 1750 | 12000 | 12000 | 0.0039 | 0.5702 | 0.5702 | 3.1013 | -3.0822 | 6.1835 | 4.8525 | 0.0195 | 5.4392 |
| 133 | Outer Race | 3 | 1725 | 12000 | 12000 | 0.0045 | 0.5804 | 0.5804 | 3.2361 | -3.0030 | 6.2391 | 4.9640 | -0.0021 | 5.5757 |

### 5.4 Frequency-domain observations

For each class, the command-line output reports five strongest non-DC bins for its first catalogue file. After the sampling-rate correction, the 0 HP examples produced these strongest bins:

| Example | Strongest displayed bins (Hz) | Maximum listed amplitude (g) |
|---|---|---:|
| Healthy 97 | 4144.36, 4144.56, 4264.20, 4264.00, 4383.83 | 0.05 |
| Inner race 105 | 3586.99, 3586.89, 2616.81, 2880.34, 2778.51 | 0.11 |
| Ball 118 | 3364.42, 3262.60, 3262.70, 1436.72, 3446.36 | 0.03 |
| Outer race 130 | 3444.55, 3336.93, 3336.84, 3444.45, 2798.67 | 0.21 |

These are the strongest individual FFT bins, not verified bearing defect frequencies. Closely spaced bins can represent the same broader peak, leakage, modulation, or a resonance. Identification of characteristic defect frequencies and sidebands would require a dedicated analysis with bearing geometry and a carefully validated method.

---

## 6. Charts and visual results

The generated project report and this report use actual file samples. The PNG files can be opened individually or included in presentations.

### 6.1 Overall findings and recording-level results

![Report summary and key findings](reports/figures/01_summary.png)

![Recording feature table](reports/figures/02_recording_features.png)

### 6.2 Waveform and amplitude comparisons

The waveform panels use one representative 0 HP file per class. RMS and kurtosis charts compare all four loads and all four catalogue conditions.

![Representative healthy and faulted DE waveforms](reports/figures/03_waveforms.png)

![RMS comparison across load](reports/figures/04_rms_by_load.png)

![Kurtosis comparison across load](reports/figures/05_kurtosis_by_load.png)

### 6.3 FFT and feature charts

![FFT spectra for representative 0 HP recordings](reports/figures/06_fft_spectra.png)

![Nine time-domain features compared by condition](reports/figures/07_all_features.png)

### 6.4 Machine-learning results

![Classifier metrics on held-out windows](reports/figures/08_model_metrics.png)

![Decision Tree and Random Forest confusion matrices](reports/figures/09_confusion_matrices.png)

---

## 7. Machine-learning experiment

### 7.1 Labels and features

The classifier target is the catalogue's four labels: Healthy, Inner Race Fault, Ball Fault, and Outer Race Fault. All four appear in the selected dataset, so no unsupported class is added. Each 0.25-second DE window receives the label of its source recording. The nine time-domain features in Section 4.2 are used as model inputs.

### 7.2 Leakage-aware file split

The code divides the **recordings first**, separately within each class, and only then creates windows. This prevents windows from a single recording being present in both training and test data.

| Split | Files | Count |
|---|---|---:|
| Training | 97, 98, 100, 105–107, 118–120, 130–132 | 12 |
| Testing | 99, 108, 121, 133 | 4 |

The test windows consist of 40 from each file/class: 160 total. The training split has 460 windows. The test set is not a full independent sample of all physical bearings: CWRU recordings at different loads may share test hardware, and each class has only one held-out recording in this split. Three of the four test files are at 3 HP and one is at 2 HP, so this is not a balanced leave-one-load-out evaluation.

### 7.3 Classifiers and parameters

- **Decision Tree:** scikit-learn `DecisionTreeClassifier`, `random_state=42`.
- **Random Forest:** 200 trees, `class_weight="balanced"`, `random_state=42`, all available CPU workers.
- **Evaluation:** accuracy and macro-averaged precision, recall and F1-score on test windows.
- No hyperparameter search or model selection on the test data was performed.
- Tree models do not require standard feature scaling for this setup.

### 7.4 Results

| Classifier | Accuracy | Macro precision | Macro recall | Macro F1 | Correct / test windows |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 1.000 | 1.000 | 1.000 | 1.000 | 160 / 160 |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 | 160 / 160 |

Both confusion matrices are diagonal. In the label order Ball, Healthy, Inner Race, Outer Race, each model predicted 40 of 40 test windows correctly for each class. The result is **window-level**: the four held-out files, not 160 independent bearings, form the source of the test observations.

### 7.5 Interpretation and warning

Perfect scores show that, on this particular split, the nine selected statistics separated the windows from the four held-out recordings. They do not prove that the models generalize to a new bearing, another dataset, a different sensor location, different fault severity, or industrial operating conditions.

Windows from a single waveform are temporally related. Aggregating many correctly classified windows from one test file can make an apparently large test sample, although the independent recording count remains four. A more demanding follow-up should hold out complete loads or, ideally, complete physical bearings/test runs in a protocol aligned with the intended deployment. It should report repeat seeds or folds and include uncertainty and per-recording metrics.

### 7.6 Example prediction

The prediction command was exercised on `108.mat`, a CWRU inner-race recording that was also one of the held-out files in the reproducible split. The model returned **Inner Race Fault**. This is a software smoke test, not an independent unseen-data result; the file's catalogue label is already known. The printed window score is a model aggregation and does not guarantee actual bearing condition.

For a genuinely new `.mat` file, the user must know its source sampling rate. The default assumes 12 kHz. For a 48 kHz recording, pass `--sampling-frequency 48000`; the inference path will anti-alias-resample it to the model's 12 kHz analysis rate.

---

## 8. Findings in the user-supplied scanned reference report

This section separates findings from the user's supplied PDF (`SCAN_20261127_122742426_compressed.pdf`) from the measurements and models implemented in this project. The scanned PDF discusses several datasets and experiments, including CWRU, FEMTO/PRONOSTIA, and C-MAPSS. Only its CWRU sections are relevant here. The PDF has no selectable text, so relevant pages were read from rendered page images and OCR; exact interpretation should be checked against the scan when making a formal citation.

### 8.1 CWRU protocol and comparison scope in the supplied report

The reference document describes a broader CWRU Drive-End experiment than this project: normal data plus nine combinations of fault type and size (0.007, 0.014, and 0.021 inch), four motor loads per class, and 48 kHz normal signals reduced to 12 kHz. It describes 2,048-sample windows with a 1,024-sample hop and approximately 4,643 windows. The project here instead uses four labels, only the 0.007-inch fault severity, and 0.25-second non-overlapping windows. These protocols and class definitions are different.

### 8.2 Reference report's evaluation-protocol result

The reference report explicitly compares random window splitting with leave-one-load-out (LOLO) evaluation. In its CWRU results chapter, it reports:

| Model / protocol from reference PDF | Accuracy reported in reference PDF | Comment |
|---|---:|---|
| Random Forest, random window split | 1.000 | Random-split result |
| Random Forest, leave-one-load-out | 0.996 ± 0.005 | Lowest held-out-load fold reported as 0.988 |
| Decision Tree, leave-one-load-out | 0.912 ± 0.076 | Weaker and more variable than its random-split result |
| Logistic Regression, leave-one-load-out | 0.960 ± 0.069 | Different model from this project's two-model scope |
| XGBoost, leave-one-load-out | 0.941 ± 0.086 | Different model from this project's two-model scope |

The report also gives random-split to LOLO accuracy drops of 0.4 percentage points for Random Forest, 8.4 points for Decision Tree, 4.0 points for Logistic Regression, and 5.8 points for XGBoost. This illustrates that a high random-window score can be optimistic when an evaluation asks the model to generalize to a held-out operating load.

The source's random-window scores and its LOLO scores do **not** measure the same task as the result in Section 7. This project's split protects against windows from the same file crossing the boundary, but only one file per class is tested; it does not perform four-fold LOLO. Therefore, the source report's 0.996 RF score must not be presented as the performance of this project's Random Forest, and the two results should not be directly ranked.

### 8.3 Reference report's feature result

For its 10-class CWRU task, the source report describes a 27-feature Random Forest. Its reported LOLO result is 0.996 ± 0.005 with a worst fold of 0.988. Its feature-ablation table reports approximately:

| Reference PDF feature set | LOLO accuracy (reported) | Interpretation in that larger experiment |
|---|---:|---|
| All 27 features | 0.996 ± 0.005 | Best reported set |
| Time-domain-only subset (10 features) | 0.941 ± 0.052 | Lower, particularly on the 0 HP fold (0.852) |
| Band energies and spectral centroid (17 features) | 0.981 ± 0.027 | Spectral summaries carry useful information |
| All except four highest-frequency bands | 0.982 ± 0.028 | High-frequency content contributed in that setup |

The reference document identifies high-frequency band-energy features among its most useful CWRU features. The current beginner project uses only nine statistical time-domain features; it does not reproduce the source's 27-feature pipeline, feature ranking, sample windows, class set, or evaluation. The source's ablation findings support spectral features as a logical future extension, not a result of this current code.

### 8.4 Reference report's error analysis

The reference text reports that most of its 18 LOLO Random Forest errors among approximately 4,640 windows came from ball-fault severity distinctions; the normal, inner-race, and outer-race classes were reported as correctly classified in that task. Its label set includes multiple defect severities and is not the same as the four-category classifier here. This source finding is useful context for why ball defects can be harder to separate, but it does not establish an error pattern for the current project (which had no errors in its one small test split).

---

## 9. Discussion

### 9.1 What the current measurements suggest

Within the selected 16 recordings at a standardized 12 kHz rate, the fault recordings generally have higher DE RMS than the healthy recordings. The average outer-race RMS is the largest of the four classes, and its average excess kurtosis is also much larger than the healthy and ball-fault averages. The inner-race recordings have RMS above the healthy examples and positive excess kurtosis. The selected ball-fault recordings have intermediate RMS but kurtosis near zero. The same-load 0 HP comparison displays this contrast without mixing the four catalogue loads.

These are associations in the selected lab sample. They do not establish that every physical inner-race, ball, or outer-race defect will have that feature ordering. Fault diameter, bearing condition, speed, load, sensor mounting, acquisition chain, structural resonance, and signal preprocessing influence measured vibration. The labels specify seeded test conditions in CWRU; the features themselves do not directly measure the condition of an arbitrary bearing.

### 9.2 Why the sampling correction was consequential

Using source sampling rates correctly is required for physical interpretation. A 48 kHz signal assigned a 12 kHz time base would be interpreted as four times longer than it is and have its frequency components mislabeled by a factor of four. Directly comparing that unfiltered spectrum against a 12 kHz signal also violates the Nyquist constraints. The anti-aliased conversion aligns both time bases and bandwidths before the comparison. As a result, healthy RMS and spectra in the corrected tables differ from the earlier output. The present report supersedes earlier uncorrected reports and scores.

### 9.3 Why the model score is only preliminary

The train/test code avoids the most immediate leakage risk: splitting windows from one recording across train and test. That design is a good minimum practice. It does not make the test set large or representative. There are four held-out recordings, one per class, and only four operating loads in the selected files. The 160 test windows are clustered within those files, so they cannot be treated as 160 independent physical tests. A classifier can exploit recording-specific characteristics in addition to general fault patterns.

The PDF supplied by the user makes the same practical point by showing a drop in some classifiers when the entire load is held out. The current project should not report “100% accurate bearing diagnosis.” It should state: “Both baseline classifiers obtained 100% window accuracy on the one deterministic, recording-separated test split of this selected CWRU subset.”

---

## 10. Limitations

1. **Small and selected dataset.** Sixteen recordings represent only four classes, one seeded defect size, one outer-race position, and four loads.
2. **Laboratory data.** These CWRU signals are not a validation study on operating industrial machinery.
3. **Hardware overlap.** Different load files may share test-rig/bearing hardware; file-level split is not guaranteed to be bearing-unit-level separation.
4. **Very small independent test set.** Only four complete recordings are held out; window-level metrics have correlated observations.
5. **One deterministic split.** The current report does not include repeated grouped cross-validation or confidence intervals for this selected experiment.
6. **Features are basic.** Only nine statistical features are used for ML. No envelope spectrum, spectral band energies, wavelets, order tracking, or learned representations are included.
7. **FFT interpretation is limited.** Top spectral bins are reported, but bearing geometry and a formal defect-frequency analysis are not implemented.
8. **Channel scope.** DE is used for reported features and ML. FE is loaded where present but not compared as a second model input.
9. **Sampling metadata.** Acquisition frequency is curated in the CSV using the CWRU/source report; it is not automatically inferred from every MATLAB file.
10. **Prediction scope.** Predictions do not provide verified ground truth, a calibrated machine-condition probability, or a maintenance recommendation.
11. **Reference-document transcription.** The supplied PDF is scanned. OCR and manual visual checks were used; any formally cited value should be checked against the PDF page image and the source author's original document.

---

## 11. Recommended next steps

1. **Strengthen evaluation.** Implement grouped evaluation by load (LOLO) and, when possible, by physical bearing/test run. Keep every window from one recording in the same fold. Report mean, standard deviation, per-class confusion matrices, and recording-level outcomes.
2. **Increase independent test recordings.** Include additional physical bearings/test sessions, not only additional windows from existing files.
3. **Use a nested development strategy.** Select features and tune hyperparameters only within training folds; reserve test folds for final evaluation.
4. **Add simple spectral summaries.** Begin with Welch PSD, carefully selected band energies, and envelope analysis after documenting bearing geometry and filter bands. Compare the additions against the nine-feature baseline under the same grouped splits.
5. **Check engineering assumptions.** Validate sensitivity to load, RPM, sensor position, and source sampling rate. Retain the source rate and resampling details in every output.
6. **Record environment and run metadata.** Save package versions, catalogue checksum, random seed, window duration, split files, and model parameters with each evaluation.
7. **Separate monitoring from diagnosis.** A future real-world deployment would need calibrated thresholds, condition-specific validation, uncertainty assessment, false-alarm/missed-alarm costs, and safety/maintenance review.

---

## 12. Conclusion

The project demonstrates a full small-scale vibration-analysis pipeline using actual CWRU MATLAB data. It extracts DE/FE channels, preserves RPM and acquisition-rate metadata, resamples the 48 kHz normal recordings to 12 kHz with anti-alias filtering, computes interpretable recording and window statistics, visualizes waveforms and FFT spectra, compares Decision Tree and Random Forest classifiers, and produces reproducible report artifacts.

For this selected data, the measured class-average RMS values increase from healthy to ball, inner-race, and outer-race conditions. The 0 HP examples show a particularly large measured RMS for the selected outer-race recording relative to the selected healthy recording. Both classifiers perfectly separated the 160 test windows in one recording-level split. Those are reportable outcomes for this subset, but the small number of held-out files and correlated windows limit their general meaning. The supplied reference PDF's more comprehensive LOLO evaluation shows why validation by complete operating condition is a valuable next step.

The engineering conclusion is therefore not that the model is ready to diagnose industrial bearings. It is that basic vibration features can distinguish these selected, labeled CWRU examples, and that reliable reporting depends on correct sampling metadata, leakage-aware splitting, transparent provenance, and restrained interpretation.

---

## References

1. Case Western Reserve University Bearing Data Center, [Download a Data File](https://engineering.case.edu/bearingdatacenter/download-data-file).
2. Case Western Reserve University Bearing Data Center, [Normal Baseline Data](https://engineering.case.edu/bearingdatacenter/normal-baseline-data).
3. Case Western Reserve University Bearing Data Center, [12k Drive End Bearing Fault Data](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data).
4. User-supplied scanned reference report, `SCAN_20261127_122742426_compressed.pdf` (not included in this repository), particularly its CWRU dataset/method section (PDF pp. 16–20) and bearing results (PDF pp. 35–40). Author/title information was not reliably available from the scanned file; confirm bibliographic metadata before submitting a formal academic citation.
5. Project-derived outputs: `reports/recording_features.csv`, `reports/model_metrics.csv`, `reports/model_recording_split.csv`, and chart files in `reports/figures/`.

---

## Appendix A — Output files

- `reports/CWRU_Bearing_Analysis_Report.pdf` — compact generated report with nine charts.
- `reports/recording_features.csv` — full-precision values for each recording.
- `reports/model_metrics.csv` — aggregate baseline test metrics.
- `reports/model_recording_split.csv` — exact files assigned to train/test.
- `reports/figures/01_summary.png` through `09_confusion_matrices.png` — individual report figures.
- `models/bearing_models.joblib` — saved Decision Tree and Random Forest bundle after running training/reporting.

## Appendix B — Interpretation of prediction score

The prediction command aggregates window predictions/scores from the saved model. This numeric output is not calibrated to the probability that a real bearing is faulty. It must not be presented as a guarantee or substituted for an inspection, vibration standard, engineering assessment, or safety decision.
