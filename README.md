# CPCS 433: Effect of Progressive Arabic Text Preprocessing on Sentiment Classification

## Goal
Study how progressive Arabic text preprocessing affects sentiment classification
differently for **TF-IDF + SVM** and **BiLSTM**. Both models are compared across the same
four preprocessing levels, using **Macro-F1** as the primary metric.

Dataset: **ArSAS** (Arabic tweets: Positive / Negative / Neutral)

## Dataset
The original ArSAS release contains 21,064 Arabic tweets. Curation keeps non-empty
Positive, Negative, and Neutral records with sentiment confidence ≥ 0.60. If a tweet ID
or stripped text key has multiple sentiment labels, every record associated with that
conflicting key is removed. Remaining duplicate IDs or texts retain the
highest-confidence record, with original order breaking ties.

This produces 18,470 curated L0 records. Cross-level deduplication then establishes a
common final population of 18,264 records:

| Class | Curated L0 | After cross-level deduplication |
|-------|-----------:|--------------------------------:|
| Negative | 7,252 | 7,202 |
| Neutral | 6,968 | 6,855 |
| Positive | 4,250 | 4,207 |
| **Total** | **18,470** | **18,264** |

## Preprocessing Levels (cumulative)

Each level includes all operations from the preceding level.

| Level | Description |
|-------|-------------|
| L0 | Original curated text without additional linguistic preprocessing. |
| L1 | Noise reduction, hashtag processing, and emoji and emoticon conversion. |
| L2 | Extended Lucene-based Arabic orthographic normalization. |
| L3 | CAMeL Tools Arabic lemmatization with negation preservation. |

## Deduplication and Splitting
Exact-text duplicate groups from L0–L3 are merged by tweet ID. Consistent-label groups
retain the earliest curated record; conflicting-label groups are removed entirely. This
excludes 151 same-label duplicate records and 55 conflicting-label records.

The retained IDs use one stratified **70/15/15** split with random seed 42. All levels
and both models share `data/splits/split_manifest.csv`.

| Split | Records | Percentage | Negative | Neutral | Positive |
|-------|--------:|-----------:|---------:|--------:|---------:|
| Train | 12,784 | 70.00% | 5,041 | 4,798 | 2,945 |
| Validation | 2,740 | 15.00% | 1,080 | 1,029 | 631 |
| Test | 2,740 | 15.00% | 1,081 | 1,028 | 631 |

## Experiments (completed)

- **Pair A:** word-level TF-IDF + linear SVM (L0–L3).
- **Pair B:** word-level BiLSTM (L0–L3).
- **Eight final experimental conditions** evaluated on the same held-out test IDs.

The vectorizer and vocabulary are fitted separately for each level using its training
partition only. Hyperparameter selection uses L0 training and validation data; the
selected model-specific settings are kept fixed across levels. The test partition is
reserved for final evaluation. Macro-F1 over the three sentiment classes is the primary
metric; accuracy, macro-precision, macro-recall, per-class scores and confusion matrices
are also reported.

### Model configurations

| Setting | TF-IDF + SVM | BiLSTM |
|---|---|---|
| Text representation | Whitespace-tokenized word unigrams and bigrams | Whitespace-tokenized word IDs and learned embeddings |
| Input settings | `min_df=1`, `lowercase=False`, smoothed IDF, L2 normalization | `min_freq=1`, length 50, right padding and truncation, PAD=0, UNK=1 |
| Selected hyperparameters | `C=5.0`, `class_weight=None` | 64 LSTM units per direction, learning rate 0.001 |
| Other fixed settings | LinearSVC, seed 42 | 64-dimensional embeddings, dropout 0.30, batch size 64, maximum 12 epochs, patience 3, seed 42 |

### Held-out test results

All values are percentages, rounded from `results/results_table.csv`.

| Model | Level | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 |
|---|---|---:|---:|---:|---:|
| SVM | L0 | 78.65 | 77.49 | 76.47 | 76.84 |
| SVM | L1 | 79.01 | 77.94 | 77.05 | 77.40 |
| SVM | L2 | 79.27 | 78.29 | 77.48 | 77.81 |
| SVM | L3 | 80.88 | 79.98 | 79.11 | **79.47** |
| BiLSTM | L0 | 76.86 | 75.16 | 75.45 | 75.26 |
| BiLSTM | L1 | 78.18 | 76.98 | 76.62 | 76.67 |
| BiLSTM | L2 | 78.10 | 76.82 | 77.25 | 76.96 |
| BiLSTM | L3 | 80.22 | 79.02 | 78.61 | **78.78** |

Both models achieve their highest test Macro-F1 at L3. Relative to L0, SVM improves
by 2.63 percentage points and BiLSTM by 3.52 percentage points. SVM maintains higher
Macro-F1 across all levels. These are descriptive results from one final run per
condition; variability across seeds and statistical significance were not assessed.

## Repository Structure

```text
├── data/
│   ├── raw/                         # ArSAS.zip for full data preparation
│   ├── cleaned/arsas_clean.csv       # Curated L0 (18,470 records)
│   ├── preprocessed/                 # L1.csv, L2.csv, L3.csv
│   ├── resources/cldr/49/            # Pinned Arabic CLDR resources
│   └── splits/split_manifest.csv     # Final shared population (18,264 IDs)
├── docs/                             # Data preparation and BiLSTM input documentation
├── notebooks/
│   ├── 01_dataset_curation.ipynb
│   ├── 02_preprocessing_exploration.ipynb
│   ├── 03_svm.ipynb
│   ├── 04_bilstm.ipynb
│   ├── 05_comparative_analysis.ipynb
│   └── bilstm_input_pipeline.ipynb   # Input preparation exploration
├── src/
│   ├── data_loader.py                # Shared load_dataset(level)
│   ├── bilstm_pipeline.py            # Shared vocabulary and encoding functions
│   └── evaluate.py                   # Shared evaluation and result logging
├── results/
│   ├── data_preparation/
│   ├── svm/                          # TF-IDF statistics, tuning and L0–L3 evaluation
│   ├── bilstm/                       # Input statistics, tuning, checkpoints and evaluation
│   ├── comparative_analysis/
│   │   ├── figures/
│   │   └── tables/
│   └── results_table.csv             # Shared validation and test metrics
├── pyproject.toml                    # Project dependencies
└── README.md
```

## Setup

Clone the repository using an account with access to it:

```bash
git clone https://github.com/d000ni/cpcs433-arabic-sentiment.git
cd cpcs433-arabic-sentiment
```

The project declares Python >=3.11 and <3.15 in `pyproject.toml`. Use separate
environments when necessary because the original preparation, SVM and BiLSTM runs
used different software environments. Linux or WSL is recommended for full data
preparation. The historical filename `data/raw/.gitkeep.` is not compatible with
Windows checkout; if it is still present, use Linux/WSL or a ZIP copy with that
placeholder omitted until the repository owner corrects it.

### Option A — Review results and rerun comparative analysis (no training)

The prepared CSVs, split manifest and saved predictions are sufficient. TensorFlow,
CAMeL Tools, GPU acceleration and the raw ArSAS archive are not required for this option.

Create a virtual environment from the repository root:

```bash
python -m venv .venv
```

Linux/macOS/WSL:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn matplotlib notebook ipykernel
python -m notebook
```

Windows PowerShell (activation is not required):

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn matplotlib notebook ipykernel
.\.venv\Scripts\python.exe -m notebook
```

Open `notebooks/05_comparative_analysis.ipynb` and run all cells. It reads the existing
results, verifies the metrics and test alignment, and regenerates comparative outputs in
`results/comparative_analysis/`. It does not fit, tune or retrain either model.

### Option B — Reproduce data preparation

Use a separate compatible environment and install the declared project dependencies
from `pyproject.toml` (the repository does not contain a `requirements.txt` file).
Notebook 02 also imports `emoji`, which is not explicitly listed in `pyproject.toml`.

```bash
python -m pip install -e .
python -m pip install emoji
camel_data -i morphology-db-msa-r13
camel_data -i disambig-mle-calima-msa-r13
```

Required CAMeL versions checked by Notebook 02:

- `camel-tools==1.6.0`
- `morphology-db-msa-r13==0.4.0`
- `disambig-mle-calima-msa-r13==0.2.5`

Obtain `ArSAS.zip` under the dataset's terms and place it at `data/raw/ArSAS.zip` if
not already available. The CLDR 49 resources required by L1 are included. Avoid
redistributing raw data or credentials without authorization.

Run the following notebooks in order from the repository checkout:

1. `01_dataset_curation.ipynb`: reproduces dataset inspection, confidence threshold
   comparison and curation, writing `data/cleaned/arsas_clean.csv`.
2. `02_preprocessing_exploration.ipynb`: applies cumulative preprocessing, writes the
   L1–L3 CSVs and constructs the final shared split manifest.

These preparation steps may be skipped when the supplied prepared data are used.

### Option C — Reproduce model experiments

Use a separate working copy when retraining or regenerating evaluation files to preserve
published experimental artifacts.

1. **SVM:** Open `notebooks/03_svm.ipynb` with the numerical Python dependencies in
   Option A. Run the TF-IDF section, followed by L0 hyperparameter selection, training
   and evaluation across all four levels. Results are written to `results/svm/` and
   the shared results table. The saved TF-IDF configuration records scikit-learn
   1.9.1; match the original environment for faithful reproduction where available.
2. **BiLSTM:** Open `notebooks/04_bilstm.ipynb` in a GPU-enabled Google Colab runtime
   with the repository available at `/content/cpcs433-arabic-sentiment` or in a
   discoverable project directory. Use `src/bilstm_pipeline.py` for the input functions;
   the exploratory input notebook is not a prerequisite. The original run recorded
   Python 3.13.16, TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.4.6, pandas 2.2.3,
   scikit-learn 1.6.1 and a Tesla T4 GPU. Enable only one of `RUN_L0_TUNING`,
   `RUN_FINAL_TRAINING` and `RUN_FINAL_EVALUATION` at a time, in that order when
   reproducing from scratch. Final training requires a fresh output directory without
   the existing frozen checkpoint inventory; preserve the original `results/bilstm/`
   artifacts and keep the shared results table available. For checkpoint evaluation,
   retain the saved tuning configuration, checkpoint inventory, vocabularies and
   model files. The notebook checks their consistency and file hashes.
3. **Comparative analysis:** After both model results are available, run
   `notebooks/05_comparative_analysis.ipynb` as described in Option A.

The saved results can be inspected without retraining. Full retraining may produce
slightly different results across hardware or dependency versions; the original
recorded environment and seed are documented in the saved configurations.

## Saved Artifacts

- `results/results_table.csv`: validation and test metrics for both models and all levels.
- `results/svm/`: TF-IDF configuration, feature statistics, tuning results and selected
  parameters; each L0–L3 directory contains metrics, predictions and confusion matrices.
- `results/bilstm/`: input configuration, tuning summaries, learning curves, selected
  parameters and frozen checkpoint inventory; each level includes a Keras checkpoint,
  vocabulary, configuration, training history and validation/test evaluation artifacts.
- `results/comparative_analysis/`: figures and CSV tables covering overall and per-class
  performance, incremental and cumulative changes, representation statistics, confusion
  matrices and paired error analysis.

## Reproducibility and Limitations

The shared loader joins every preprocessing level with the same split manifest and
returns the corresponding partitions in manifest order. The comparative notebook
recomputes metrics from the saved predictions and checks tweet ID and label alignment.
Preprocessing effects are cumulative and conditional on previous operations; they are
not isolated ablation effects. The single-dataset, single-run design limits the scope
of the conclusions. Package versions are not fully locked across all stages.

## References
- Elmadany, A. A., Mubarak, H., & Magdy, W. (2018). [ArSAS: An Arabic Speech-Act and Sentiment Corpus of Tweets](https://www.research.ed.ac.uk/files/54743525/arabic_speech_act.pdf). LREC 2018 Workshop on Open-Source Arabic Corpora and Processing Tools.
- Apache Lucene. [ArabicNormalizer](https://lucene.apache.org/core/4_5_0/analyzers-common/org/apache/lucene/analysis/ar/ArabicNormalizer.html).
- Unicode Consortium. [Unicode CLDR 49](https://cldr.unicode.org/downloads/cldr-49).
- Obeid, O. et al. (2020). [CAMeL Tools: An Open Source Python Toolkit for Arabic Natural Language Processing](https://aclanthology.org/2020.lrec-1.868/). LREC 2020.

## Team

CPCS 433 — Department of Computer Science, King Abdulaziz University.

Jana Ageel, Sara Jafar, Sundos Alkhateeb, and Danah Alfaqih.

## Team Workflow

- Pull before making changes and work only on assigned files.
- Preserve the shared dataset, split manifest and published model results.
- Commit changes with descriptive messages and push to the agreed branch.
- Keep access credentials, virtual environments and temporary files out of commits.
