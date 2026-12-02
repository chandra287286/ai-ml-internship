
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

DATA_PATH = "data/expanded_dataset.csv"
MODEL_PATH = "models/tuned_model.pkl"
DOCS_DIR = Path("docs")
REPORT_PATH = DOCS_DIR / "model_performance.md"
CONFUSION_PATH = DOCS_DIR / "confusion_matrix.png"

DOCS_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. Load dataset and tuned model
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)
tuned_model = joblib.load(MODEL_PATH)

print("Dataset shape:", df.shape)

# --------------------------------------------------
# 3. Prepare features (same as training)
# --------------------------------------------------

X = pd.DataFrame()

X["combined_text"] = (
    df["system_prompt"].fillna("").astype(str)
    + " "
    + df["test_question"].fillna("").astype(str)
)

X["question_word_count"] = (
    df["test_question"].fillna("").astype(str).apply(
        lambda question: len(question.split())
    )
)

X["question_prompt_length_ratio"] = (
    df["test_question"].fillna("").astype(str).str.len()
    / df["system_prompt"].fillna("").astype(str).str.len().replace(0, 1)
)

y = df["category"]

# --------------------------------------------------
# 4. Create stratified train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# --------------------------------------------------
# 5. Clone tuned model and train only on training data
# --------------------------------------------------

evaluation_model = clone(tuned_model)

evaluation_model.fit(X_train, y_train)

# --------------------------------------------------
# 6. Generate test predictions
# --------------------------------------------------

y_pred = evaluation_model.predict(X_test)

# --------------------------------------------------
# 7. Calculate evaluation metrics
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision_macro = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)

recall_macro = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)

f1_macro = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

precision_weighted = precision_score(
    y_test, y_pred, average="weighted", zero_division=0
)

recall_weighted = recall_score(
    y_test, y_pred, average="weighted", zero_division=0
)

f1_weighted = f1_score(
    y_test, y_pred, average="weighted", zero_division=0
)

balanced_accuracy = balanced_accuracy_score(y_test, y_pred)

# --------------------------------------------------
# 8. Calculate multiclass ROC-AUC
# --------------------------------------------------

roc_auc_macro = None
roc_auc_weighted = None

if hasattr(evaluation_model, "predict_proba"):
    y_prob = evaluation_model.predict_proba(X_test)

    roc_auc_macro = roc_auc_score(
        y_test,
        y_prob,
        labels=evaluation_model.classes_,
        multi_class="ovr",
        average="macro"
    )

    roc_auc_weighted = roc_auc_score(
        y_test,
        y_prob,
        labels=evaluation_model.classes_,
        multi_class="ovr",
        average="weighted"
    )

# --------------------------------------------------
# 9. Print metrics
# --------------------------------------------------

metrics = {
    "Accuracy": accuracy,
    "Macro Precision": precision_macro,
    "Macro Recall": recall_macro,
    "Macro F1-score": f1_macro,
    "Weighted Precision": precision_weighted,
    "Weighted Recall": recall_weighted,
    "Weighted F1-score": f1_weighted,
    "Balanced Accuracy": balanced_accuracy,
    "Macro ROC-AUC (OVR)": roc_auc_macro,
    "Weighted ROC-AUC (OVR)": roc_auc_weighted
}

print("\nTEST SET EVALUATION RESULTS")
print("-" * 45)

for metric_name, value in metrics.items():
    if value is not None:
        print(f"{metric_name}: {value:.4f}")
    else:
        print(f"{metric_name}: Not available")

# --------------------------------------------------
# 10. Generate confusion matrix
# --------------------------------------------------

labels = evaluation_model.classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

fig, ax = plt.subplots(figsize=(12, 10))

image = ax.imshow(cm, interpolation="nearest", cmap="Blues")

ax.set_title("Confusion Matrix - Tuned Model")
ax.set_xlabel("Predicted Category")
ax.set_ylabel("Actual Category")

ax.set_xticks(np.arange(len(labels)))
ax.set_yticks(np.arange(len(labels)))

ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticklabels(labels)

# Display values inside cells
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="black"
        )

fig.colorbar(image, ax=ax)
fig.tight_layout()

fig.savefig(CONFUSION_PATH, dpi=300, bbox_inches="tight")
plt.close(fig)

print("\nConfusion matrix saved:", CONFUSION_PATH)

# --------------------------------------------------
# 11. Generate per-category classification report
# --------------------------------------------------

class_report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(class_report).transpose()

# --------------------------------------------------
# 12. Create performance report
# --------------------------------------------------

metric_rows = []

interpretations = {
    "Accuracy": "Overall proportion of correctly classified questions.",
    "Macro Precision": "Average precision across all categories, treating each category equally.",
    "Macro Recall": "Average recall across all categories, treating each category equally.",
    "Macro F1-score": "Harmonic mean of macro precision and macro recall; the primary metric.",
    "Weighted Precision": "Precision averaged according to the number of examples in each category.",
    "Weighted Recall": "Recall averaged according to the number of examples in each category.",
    "Weighted F1-score": "F1-score averaged according to category support.",
    "Balanced Accuracy": "Average recall across the categories.",
    "Macro ROC-AUC (OVR)": "Average one-vs-rest ability to rank each category above the others.",
    "Weighted ROC-AUC (OVR)": "One-vs-rest ROC-AUC averaged using category support."
}

for name, value in metrics.items():
    metric_rows.append({
        "Metric": name,
        "Score": f"{value:.4f}" if value is not None else "Not available",
        "Interpretation": interpretations[name]
    })

metrics_df = pd.DataFrame(metric_rows)

report = f"""# Model Performance Evaluation

## 1. Problem Type

This project performs multiclass classification.
The model predicts one of 10 categories for a given question.

## 2. Evaluation Setup

- Dataset: `data/expanded_dataset.csv`
- Total records: {len(df)}
- Training records: {len(X_train)}
- Test records: {len(X_test)}
- Number of categories: {len(labels)}
- Model: Tuned Logistic Regression with TF-IDF
- Split: Stratified 80/20 train-test split
- Random state: 42
- Evaluation: Predictions on the held-out test split

The tuned model's hyperparameters were retained, but a fresh
pipeline was fitted using only the training split to prevent
test-set leakage from the previously full-data-trained artifact.

## 3. Evaluation Metrics

{metrics_df.to_markdown(index=False)}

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

{report_df.round(4).to_markdown()}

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
"""

REPORT_PATH.write_text(report, encoding="utf-8")

print("\nPer-category report:")
print(report_df.round(4))

print("\nPerformance report saved:", REPORT_PATH)
print("\nMODEL EVALUATION COMPLETED")
