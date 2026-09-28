"""
HealBridge AI — Model Accuracy Evaluator
Run: python evaluate_model.py
Output: model_accuracy_results.txt
"""

import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ── Load artifacts ──────────────────────────────────────────────────────────
print("Loading model artifacts...")

with open("model_disease.pkl", "rb") as f:
    model = pickle.load(f)

with open("disease_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("disease_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

with open("All Symptoms.txt") as f:
    all_symptoms = [line.strip() for line in f.readlines()]

# ── Load test data ──────────────────────────────────────────────────────────
print("Loading test data...")

test_df  = pd.read_csv("Testing.csv")
train_df = pd.read_csv("Training.csv")
train_df.drop(columns=[c for c in train_df.columns if "Unnamed" in c], inplace=True)

X_test   = test_df[all_symptoms].values
y_labels = test_df["prognosis"].values

X_train        = train_df[all_symptoms].values
y_train_labels = train_df["prognosis"].values

# ── Encode labels ───────────────────────────────────────────────────────────
disease_list = list(encoder.categories_[0])
y_true       = np.array([disease_list.index(l) for l in y_labels])
y_train_true = np.array([disease_list.index(l) for l in y_train_labels])

# ── Predict ─────────────────────────────────────────────────────────────────
print("Running predictions...")

X_test_scaled  = scaler.transform(X_test)
X_train_scaled = scaler.transform(X_train)

y_pred       = model.predict(X_test_scaled)
y_train_pred = model.predict(X_train_scaled)

# ── Metrics ─────────────────────────────────────────────────────────────────
test_acc  = accuracy_score(y_true, y_pred) * 100
train_acc = accuracy_score(y_train_true, y_train_pred) * 100
correct   = int((y_true == y_pred).sum())
total     = len(y_true)
wrong     = total - correct

report = classification_report(
    y_true, y_pred,
    target_names=encoder.categories_[0],
    digits=2
)

# ── Find misclassified samples ───────────────────────────────────────────────
misclassified = []
for i, (true, pred) in enumerate(zip(y_true, y_pred)):
    if true != pred:
        misclassified.append({
            "row":       i + 1,
            "actual":    disease_list[true],
            "predicted": disease_list[pred],
        })

# ── Write results file ───────────────────────────────────────────────────────
output_file = "model_accuracy_results.txt"
timestamp   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

with open(output_file, "w", encoding="utf-8") as out:
    out.write("=" * 65 + "\n")
    out.write("  HEALBRIDGE AI — MODEL ACCURACY REPORT\n")
    out.write("=" * 65 + "\n")
    out.write(f"  Model     : {type(model).__name__}\n")
    out.write(f"  Dataset   : Kaggle Symptom-Disease Dataset\n")
    out.write(f"  Features  : {len(all_symptoms)} symptoms (binary)\n")
    out.write(f"  Classes   : {len(disease_list)} diseases\n")
    out.write("=" * 65 + "\n\n")

    out.write("-" * 65 + "\n")
    out.write("  ACCURACY SUMMARY\n")
    out.write("-" * 65 + "\n")
    out.write(f"  Test  Accuracy : {test_acc:.2f}%  ({correct}/{total} correct)\n")
    out.write(f"  Train Accuracy : {train_acc:.2f}%\n")
    out.write(f"  Wrong          : {wrong} prediction(s)\n\n")

    if misclassified:
        out.write("-" * 65 + "\n")
        out.write("  MISCLASSIFIED SAMPLES\n")
        out.write("-" * 65 + "\n")
        for m in misclassified:
            out.write(f"  Row {m['row']:>3} | Actual: {m['actual']:<35} Predicted: {m['predicted']}\n")
        out.write("\n")

    out.write("-" * 65 + "\n")
    out.write("  PER-CLASS REPORT (precision / recall / f1 / support)\n")
    out.write("-" * 65 + "\n")
    out.write(report)
    out.write("\n")

    out.write("=" * 65 + "\n")
    out.write("  END OF REPORT\n")
    out.write("=" * 65 + "\n")

# ── Print summary to console ─────────────────────────────────────────────────
print()
print("=" * 65)
print("  HEALBRIDGE AI — MODEL ACCURACY REPORT")
print("=" * 65)
print(f"  Model         : {type(model).__name__}")
print(f"  Test Accuracy : {test_acc:.2f}%  ({correct}/{total} correct)")
print(f"  Train Accuracy: {train_acc:.2f}%")
print(f"  Wrong         : {wrong} prediction(s)")
if misclassified:
    for m in misclassified:
        print(f"  Miss          : Row {m['row']} — '{m['actual']}' predicted as '{m['predicted']}'")
print("=" * 65)
print(f"\nFull report saved to: {output_file}")
