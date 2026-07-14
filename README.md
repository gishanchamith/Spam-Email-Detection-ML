# Spam Email Detection (ML)

Classical machine learning spam classifier built on the [UCI Spambase dataset](https://archive.ics.uci.edu/dataset/94/spambase). The project reproduces standard Naive Bayes / SVM baselines, then improves on them with preprocessing, feature selection, hyperparameter tuning, and ensembling — no deep learning involved.

**Best model: Random Forest — 94.7% accuracy / 93.1% F1 on the held-out test set.**

## Dataset

- 4,601 emails, 57 numeric features, binary label (`1` = spam, `0` = non-spam)
- Features: 48 word-frequency, 6 character-frequency, 3 capital-letter run-length stats
- Class balance: 2,788 non-spam / 1,813 spam, no missing values
- Source files: [spambase.data](spambase.data), [spambase.names](spambase.names), [spambase.DOCUMENTATION](spambase.DOCUMENTATION)

## Approach

1. **EDA** — checked sparsity/skew of word-frequency features ([eda_plots.png](eda_plots.png))
2. **Preprocessing** — `log1p` transform on skewed features + `StandardScaler`
3. **Baselines** — Gaussian Naive Bayes and SVM (RBF), evaluated with 10-fold stratified CV
4. **Improvements** — `SelectKBest` feature selection, Random Forest, `GridSearchCV`-tuned SVM, soft-voting ensemble (tuned SVM + Random Forest)
5. **Model selection** — best CV model (Random Forest) retrained on the full training split and scored once on the held-out test set

Full write-up with reasoning and interpretation: [spam_detection_report_draft.md](spam_detection_report_draft.md).

## Results

Cross-validated comparison (training set, 10-fold stratified CV):

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.9519 | 0.9517 | 0.9248 | 0.9380 |
| Voting Ensemble | 0.9508 | 0.9453 | 0.9290 | 0.9370 |
| Tuned SVM | 0.9427 | 0.9355 | 0.9179 | 0.9266 |
| SVM (baseline) | 0.9380 | 0.9353 | 0.9055 | 0.9201 |
| Naive Bayes (baseline) | 0.8383 | 0.7259 | 0.9483 | 0.8222 |

Final test set (Random Forest, held out during model selection):

| Metric | Value |
|---|---:|
| Accuracy | 0.9468 |
| Precision | 0.9511 |
| Recall | 0.9118 |
| F1-score | 0.9311 |

See [all_results.csv](all_results.csv), [baseline_results.json](baseline_results.json), [final_test_results.json](final_test_results.json), and the confusion matrices ([baseline](baseline_confusion_matrices.png), [final model](final_model_test_confusion_matrix.png)) for details.

## Project structure

```
ml.ipynb                              # full pipeline: EDA, preprocessing, training, evaluation
spambase.data                         # dataset
spambase.names / .DOCUMENTATION       # dataset schema and description
spam_detection_report_draft.md        # written report
eda_plots.png                         # exploratory data analysis plots
baseline_confusion_matrices.png       # Naive Bayes / SVM confusion matrices
final_model_test_confusion_matrix.png # Random Forest confusion matrix on test set
baseline_results.json                 # baseline CV metrics
all_results.csv                       # full model comparison
final_test_results.json               # final held-out test metrics
```

## Getting started

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook ml.ipynb
```

Run the notebook top to bottom; it reads `spambase.data` directly and regenerates the plots/metrics/JSON outputs described above.
