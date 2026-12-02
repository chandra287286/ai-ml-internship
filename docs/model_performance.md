# Model Performance Evaluation

## 1. Problem Type

This project performs multiclass classification.
The model predicts one of 10 categories for a given question.

## 2. Evaluation Setup

- Dataset: `data/expanded_dataset.csv`
- Total records: 200
- Training records: 160
- Test records: 40
- Number of categories: 10
- Model: Tuned Logistic Regression with TF-IDF
- Split: Stratified 80/20 train-test split
- Random state: 42
- Evaluation: Predictions on the held-out test split

The tuned model's hyperparameters were retained, but a fresh
pipeline was fitted using only the training split to prevent
test-set leakage from the previously full-data-trained artifact.

## 3. Evaluation Metrics

| Metric                 |   Score | Interpretation                                                           |
|:-----------------------|--------:|:-------------------------------------------------------------------------|
| Accuracy               |       1 | Overall proportion of correctly classified questions.                    |
| Macro Precision        |       1 | Average precision across all categories, treating each category equally. |
| Macro Recall           |       1 | Average recall across all categories, treating each category equally.    |
| Macro F1-score         |       1 | Harmonic mean of macro precision and macro recall; the primary metric.   |
| Weighted Precision     |       1 | Precision averaged according to the number of examples in each category. |
| Weighted Recall        |       1 | Recall averaged according to the number of examples in each category.    |
| Weighted F1-score      |       1 | F1-score averaged according to category support.                         |
| Balanced Accuracy      |       1 | Average recall across the categories.                                    |
| Macro ROC-AUC (OVR)    |       1 | Average one-vs-rest ability to rank each category above the others.      |
| Weighted ROC-AUC (OVR) |       1 | One-vs-rest ROC-AUC averaged using category support.                     |

## 4. Primary Optimisation Metric

**Primary metric: Macro F1-score**

Macro F1 is selected because this is a 10-category classification
problem in which every category is important. It balances precision
and recall and gives each category equal weight.

Accuracy is also reported, but it can hide weak performance in
individual categories. Macro F1 provides a more balanced view.

## 5. Confusion Matrix

The confusion matrix compares actual categories with predicted
categories. Correct predictions appear along the diagonal.
Off-diagonal values show which categories are confused.

![Confusion Matrix](confusion_matrix.png)

The image is saved at `docs/confusion_matrix.png`.

## 6. Per-Category Performance

|                         |   precision |   recall |   f1-score |   support |
|:------------------------|------------:|---------:|-----------:|----------:|
| Artificial Intelligence |           1 |        1 |          1 |         4 |
| Career Guidance         |           1 |        1 |          1 |         4 |
| Conversation Memory     |           1 |        1 |          1 |         4 |
| Data Structures         |           1 |        1 |          1 |         4 |
| LLM                     |           1 |        1 |          1 |         4 |
| Machine Learning        |           1 |        1 |          1 |         4 |
| Ollama                  |           1 |        1 |          1 |         4 |
| Python                  |           1 |        1 |          1 |         4 |
| SQL                     |           1 |        1 |          1 |         4 |
| System Prompts          |           1 |        1 |          1 |         4 |
| accuracy                |           1 |        1 |          1 |         1 |
| macro avg               |           1 |        1 |          1 |        40 |
| weighted avg            |           1 |        1 |          1 |        40 |

## 7. Regression Metrics

RMSE and MAE are not applicable because the target is a category,
not a continuous numerical value. Applying regression metrics
to arbitrary category numbers would be misleading.

## 8. Limitations

- The dataset is synthetic and template-generated.
- Repeated templates and category-specific vocabulary may make
  classification easier than real-world use.
- The test set is a held-out portion of the same dataset, not
  an independently collected external dataset.
- A high score does not establish real-world generalisation.
- The model should be tested on independently written questions
  before deployment.

## 9. Conclusion

The tuned model was evaluated using accuracy, precision, recall,
F1-score, balanced accuracy, and multiclass ROC-AUC.

Macro F1-score is the primary metric because it evaluates
performance across all categories equally.
