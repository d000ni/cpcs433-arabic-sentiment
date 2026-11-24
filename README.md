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
and planned models share `data/splits/split_manifest.csv`.

| Split | Records | Percentage | Negative | Neutral | Positive |
|-------|--------:|-----------:|---------:|--------:|---------:|
| Train | 12,784 | 70.00% | 5,041 | 4,798 | 2,945 |
| Validation | 2,740 | 15.00% | 1,080 | 1,029 | 631 |
| Test | 2,740 | 15.00% | 1,081 | 1,028 | 631 |

## Experiments
- **Pair A:** TF-IDF + SVM on L0 to L3 (4 planned runs)
- **Pair B:** BiLSTM on L0 to L3 (4 planned runs)
- Total: 8 planned experiments using the same split manifest and **Macro-F1** as the
  primary metric

Data-dependent feature extraction and vocabulary construction will be fitted exclusively
on the training partition. Dataset preparation is complete; model implementation and
experiments are planned work.

## Repository Structure
Essential project files are:

```text
├── data/
│   ├── raw/
│   │   └── ArSAS.zip                  # Local source; ignored by git
│   ├── cleaned/
│   │   └── arsas_clean.csv            # Curated L0
│   ├── preprocessed/
│   │   ├── L1.csv
│   │   ├── L2.csv
│   │   └── L3.csv
│   ├── resources/cldr/49/             # Pinned Arabic CLDR resources
│   └── splits/
│       └── split_manifest.csv         # Shared split manifest
├── notebooks/
│   ├── 01_dataset_curation.ipynb
│   └── 02_preprocessing_exploration.ipynb
├── requirements.txt
└── README.md
```

## Setup
CAMeL Tools 1.6.0 requires Python ≥3.11 and declares support for Python 3.11–3.14.
Linux or WSL is recommended.

1. Clone the repository and enter it:

   ```bash
   git clone <repo-url>
   cd cpcs433-arabic-sentiment
   ```

2. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   ```

3. Install dependencies and the two required CAMeL model-data packages:

   ```bash
   python -m pip install -r requirements.txt
   camel_data -i morphology-db-msa-r13
   camel_data -i disambig-mle-calima-msa-r13
   ```

   Required versions, verified by Notebook 02:

   - `camel-tools==1.6.0`
   - `morphology-db-msa-r13==0.4.0`
   - `disambig-mle-calima-msa-r13==0.2.5`

4. Obtain `ArSAS.zip` under the dataset's terms and place it at
   `data/raw/ArSAS.zip`. The CLDR 49 resources needed by L1 are included in the
   repository.

## How to Run
Run both notebooks from the repository root, in order:

1. `notebooks/01_dataset_curation.ipynb`

   - Reads `data/raw/ArSAS.zip`.
   - Reproduces the inspection, threshold comparison, and curation policy.
   - Writes `data/cleaned/arsas_clean.csv` with 18,470 rows and 7 columns.

2. `notebooks/02_preprocessing_exploration.ipynb`

   - Reads the curated L0 dataset and applies L1, L2, and L3 cumulatively.
   - Writes `data/preprocessed/L1.csv`, `L2.csv`, and `L3.csv`.
   - Performs common cross-level deduplication and writes
     `data/splits/split_manifest.csv` with 18,264 IDs.

## References
- Elmadany, A. A., Mubarak, H., & Magdy, W. (2018). [ArSAS: An Arabic Speech-Act and Sentiment Corpus of Tweets](https://www.research.ed.ac.uk/files/54743525/arabic_speech_act.pdf). LREC 2018 Workshop on Open-Source Arabic Corpora and Processing Tools.
- Apache Lucene. [ArabicNormalizer](https://lucene.apache.org/core/4_5_0/analyzers-common/org/apache/lucene/analysis/ar/ArabicNormalizer.html).
- Unicode Consortium. [Unicode CLDR 49](https://cldr.unicode.org/downloads/cldr-49).
- Obeid, O. et al. (2020). [CAMeL Tools: An Open Source Python Toolkit for Arabic Natural Language Processing](https://aclanthology.org/2020.lrec-1.868/). LREC 2020.

## Team Workflow
- Pull before you start working: `git pull`
- Work only on your own files or folders to avoid conflicts
- Commit with clear messages, then `git push`
