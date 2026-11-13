# CPCS 433: Effect of Progressive Arabic Text Preprocessing on Sentiment Classification

## Goal
Study how progressive Arabic text preprocessing affects sentiment classification
differently for **TF-IDF + SVM** and **BiLSTM**. Both models are compared across the same
four preprocessing levels, using **Macro-F1** as the primary metric.

Dataset: **ArSAS** (Arabic tweets: Positive / Negative / Neutral)

## Preprocessing Levels (cumulative)
| Level | Description |
|-------|-------------|
| L0 | Original / preserved text |
| L1 | Noise reduction |
| L2 | Arabic form normalization |
| L3 | Lemmatization |

## Experiments
- **Pair A:** TF-IDF + SVM on L0 to L3 (4 runs)
- **Pair B:** BiLSTM on L0 to L3 (4 runs)
- Total: 8 experiments, same fixed train / validation / test split

## Repository Structure
```
├── data/
│   ├── raw/          # Original ArSAS files (not tracked by git)
│   ├── processed/    # L0, L1, L2, L3 versions of the data
│   └── splits/       # Fixed train / validation / test split
├── src/              # Reusable code (preprocessing, evaluation, svm, bilstm)
├── notebooks/        # Exploration and experiment notebooks
├── results/
│   ├── svm/          # Pair A results
│   ├── bilstm/       # Pair B results
│   └── figures/      # Comparison charts
├── docs/             # Shared setup notes
├── requirements.txt
└── README.md
```

## Setup
1. Clone the repository:
   ```
   git clone <repo-url>
   cd cpcs433-arabic-sentiment
   ```
2. Create a virtual environment:
   ```
   python -m venv venv
   ```
3. Activate it:
   - Mac / Linux: `source venv/bin/activate`
   - Windows: `venv\Scripts\activate`
4. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
5. Download the ArSAS dataset and place it in `data/raw/`.

## How to Run
_To be completed after the preprocessing and model code are finished._

## Team Workflow
- Pull before you start working: `git pull`
- Work only on your own files or folders to avoid conflicts
- Commit with clear messages, then `git push`
