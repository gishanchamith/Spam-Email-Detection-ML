# Spam Detection Using Classical Machine Learning on the UCI Spambase Dataset

## 1. Introduction

This project investigates the task of spam e-mail detection using classical machine learning methods on the UCI Spambase dataset. The goal is to classify each e-mail as either spam or non-spam based on handcrafted frequency-based features extracted from the message content. Deep learning methods were not used, in accordance with the assignment requirements.

The project had two main objectives. First, I reproduced classical baseline results using Naive Bayes and Support Vector Machine (SVM) models, which are commonly used benchmark models for spam filtering. Second, I proposed and tested several improvements, including improved preprocessing, feature selection, hyperparameter tuning, and ensemble learning.

## 2. Dataset Description

The UCI Spambase dataset contains `4601` e-mail instances and `57` input features, along with one binary target label:

- `0` = non-spam
- `1` = spam

The features consist of:

- `48` word frequency features
- `6` character frequency features
- `3` capital-letter run-length features

The class distribution is moderately imbalanced but still acceptable for standard supervised learning:

- Non-spam: `2788`
- Spam: `1813`

No missing values were found in the dataset.

## 3. Exploratory Data Analysis

Initial exploratory analysis showed that the dataset is clean, but many of the word-frequency features are highly sparse. Several word-related variables contain mostly zeros, indicating that many suspicious keywords appear only in a subset of e-mails. In addition, many frequency variables are strongly right-skewed, with a large concentration near zero and a small number of much larger values.

Because of this, a `log1p` transformation was applied to the word-frequency features. This reduces skewness while preserving zero values, which is useful for models that are sensitive to feature scale and distribution. After the log transform, all features were standardized using `StandardScaler`, which is especially important for SVM-based classification.

## 4. Methodology

### 4.1 Train-Test Split

The dataset was split into training and testing sets using an 80:20 stratified split to preserve the class distribution. All model selection and cross-validation were performed on the training set, while the test set was kept separate for the final evaluation.

### 4.2 Baseline Models

Two classical baseline models were implemented:

- Gaussian Naive Bayes
- SVM with RBF kernel

These models were evaluated using `10-fold Stratified Cross-Validation` on the training data. The following performance metrics were used:

- Accuracy
- Precision
- Recall
- F1-score

These metrics were selected because spam detection is not only about overall correctness, but also about balancing false positives and false negatives. In particular, F1-score is important because it captures the tradeoff between precision and recall.

### 4.3 Proposed Improvements

To improve over the baseline, the following strategies were tested:

- Log transformation of skewed word-frequency features
- Feature selection using `SelectKBest`
- Random Forest classification
- Hyperparameter tuning of SVM using `GridSearchCV`
- Soft voting ensemble combining tuned SVM and Random Forest

## 5. Baseline Results

The reproduced baseline results on the training set using 10-fold cross-validation were:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Naive Bayes | 0.8313 | 0.7168 | 0.9483 | 0.8162 |
| SVM (RBF) | 0.9399 | 0.9345 | 0.9117 | 0.9229 |

### Interpretation

The Naive Bayes model achieved very high recall, which means it correctly identified most spam messages. However, its precision was much lower, meaning it also produced more false positives. This behavior is common in spam filtering, where Naive Bayes often favors recall.

The baseline SVM performed much better overall, with strong balance across all metrics. Its much higher F1-score indicates that it provides a better tradeoff between detecting spam and avoiding incorrect spam predictions on normal e-mails.

## 6. Improvement Experiments

### 6.1 Feature Selection

Feature selection was tested using `SelectKBest` with several values of `k`:

- `k = 20`
- `k = 30`
- `k = 40`
- `k = 57`

The best result occurred at `k = 57`, meaning that retaining all features gave the strongest performance. This suggests that, for this dataset, aggressive feature reduction removed useful signal rather than improving generalization.

### 6.2 Random Forest

Random Forest was evaluated as a nonlinear ensemble of decision trees:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.9552 | 0.9530 | 0.9324 | 0.9425 |

This model outperformed both baseline models and achieved the best cross-validated F1-score among all tested approaches.

### 6.3 Tuned SVM

The SVM was tuned using grid search over the following parameter space:

- `C`: `[0.1, 1, 10, 100]`
- `gamma`: `['scale', 'auto', 0.01, 0.001]`
- `kernel`: `['rbf', 'linear']`

The best configuration found was:

- `C = 10`
- `gamma = auto`
- `kernel = rbf`

Its performance was:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Tuned SVM | 0.9454 | 0.9367 | 0.9241 | 0.9302 |

This improved the baseline SVM, especially in recall and F1-score.

### 6.4 Voting Ensemble

A soft voting ensemble combining the tuned SVM and Random Forest was also tested:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Voting Ensemble | 0.9541 | 0.9484 | 0.9345 | 0.9413 |

The ensemble performed very strongly, but it was still slightly below the Random Forest in terms of cross-validated F1-score.

## 7. Overall Model Comparison

The full cross-validated comparison is shown below:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.9552 | 0.9530 | 0.9324 | 0.9425 |
| Voting Ensemble | 0.9541 | 0.9484 | 0.9345 | 0.9413 |
| Tuned SVM | 0.9454 | 0.9367 | 0.9241 | 0.9302 |
| SVM (baseline) | 0.9399 | 0.9345 | 0.9117 | 0.9229 |
| SVM + feature selection (`k=57`) | 0.9399 | 0.9345 | 0.9117 | 0.9229 |
| Naive Bayes | 0.8313 | 0.7168 | 0.9483 | 0.8162 |

Based on cross-validation, `Random Forest` was selected as the final model.

## 8. Final Test Set Evaluation

After selecting the best model using cross-validation, Random Forest was trained on the training split and evaluated on the held-out test set.

### Test Results

| Metric | Value |
|---|---:|
| Accuracy | 0.9468 |
| Precision | 0.9511 |
| Recall | 0.9118 |
| F1-score | 0.9311 |

These results confirm that the model generalizes well to unseen data. The test-set F1-score remained high and close to the cross-validation estimate, which suggests that the chosen model is stable and not heavily overfitted.

## 9. Discussion

Several important observations can be made from the experiments:

- Classical machine learning methods are highly effective for spam detection on this dataset.
- SVM clearly outperformed Naive Bayes as a baseline, especially in precision and overall F1-score.
- The proposed preprocessing helped build a more reliable feature representation for the models.
- Feature selection did not improve performance, indicating that the original feature set already contains useful information across many variables.
- Random Forest achieved the best overall balance between precision and recall.
- The voting ensemble was competitive, but it did not surpass the Random Forest model.

An important practical observation is that Naive Bayes may still be useful when spam recall is the top priority, since it detected a very large portion of spam messages. However, for a better overall balance and fewer false alarms, Random Forest was the stronger choice in this study.

## 10. Conclusion

This project successfully reproduced classical baseline models for spam detection using the UCI Spambase dataset and then extended them with several justified improvements. Among all tested models, Random Forest achieved the best overall performance, with a cross-validated F1-score of `0.9425` and a held-out test F1-score of `0.9311`.

The study shows that strong spam detection performance can be achieved without deep learning by using appropriate preprocessing, careful model comparison, and systematic hyperparameter tuning. This makes classical machine learning a practical and effective solution for structured spam classification tasks.

## 11. Limitations and Future Work

This work can be improved further in several ways:

- Use nested cross-validation for even stricter model selection
- Explore class weighting or threshold tuning for precision-recall tradeoffs
- Add ROC-AUC and PR-AUC for a more complete evaluation
- Investigate model interpretability using feature importance analysis
- Compare against additional classical methods such as Logistic Regression, Decision Trees, or XGBoost if allowed

## 12. Benchmark Comparison Placeholder

This section should be customized using the exact benchmark or reference paper chosen for the assignment.

Suggested wording:

"The baseline models in this study were selected to align with commonly reported classical spam-detection benchmarks, particularly Naive Bayes and SVM. The reproduced results showed that SVM provided a strong baseline, while the proposed Random Forest improvement achieved higher overall performance on the Spambase dataset. Differences between this study and published benchmarks may be due to differences in train-test splits, preprocessing steps, validation strategy, or implementation details."

## 13. Short Viva / Presentation Summary

If you need to explain the project quickly, you can say:

"I worked on spam e-mail detection using the UCI Spambase dataset. First, I reproduced classical baselines using Naive Bayes and SVM. Then I improved the pipeline using log transformation, scaling, feature selection, hyperparameter tuning, Random Forest, and a voting ensemble. The best final model was Random Forest, which achieved about 94.7% accuracy and 93.1% F1-score on the held-out test set."
