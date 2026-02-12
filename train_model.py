# train_model.py
# Purpose: Train and evaluate ML models for ransomware detection
# Author: Tarun Reddy

import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from datetime import datetime

# -----------------------------
# Load Dataset
# -----------------------------
DATA_PATH = "data/simulated_file_activity.csv"
df = pd.read_csv(DATA_PATH)

print("✅ Dataset loaded successfully.")
print(f"Total records: {len(df)}")

# -----------------------------
# Feature Selection (FINAL)
# -----------------------------
# We use ONLY these 5 features
X = df[[
    "files_created",
    "files_modified",
    "files_deleted",
    "avg_file_size_kb",
    "file_renames"
]]

y = df["label"]

print(f"🧮 Using {X.shape[1]} features for training:")
print(list(X.columns))

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"📚 Training samples: {len(X_train)}")
print(f"🧪 Testing samples: {len(X_test)}")

# -----------------------------
# Feature Scaling
# -----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Models
# -----------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}

# -----------------------------
# Train & Evaluate Models
# -----------------------------
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results[name] = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1
    }

    print(f"\n📊 {name} Results:")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")

# -----------------------------
# Select Best Model (by F1)
# -----------------------------
best_model_name = max(results, key=lambda x: results[x]["F1"])
best_model = models[best_model_name]

print(f"\n🏆 Best Model Selected: {best_model_name}")

# -----------------------------
# Save Model & Scaler
# -----------------------------
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(best_model, "models/ransomware_detector.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("💾 Model saved to models/ransomware_detector.pkl")
print("💾 Scaler saved to models/scaler.pkl")

# -----------------------------
# Detailed Evaluation
# -----------------------------
y_pred_best = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_best)
report = classification_report(y_test, y_pred_best, digits=4)

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# Save evaluation report
report_path = f"reports/training_results_{timestamp}.txt"
with open(report_path, "w") as f:
    f.write(f"Best Model: {best_model_name}\n\n")
    f.write(report)

print(f"🧾 Training report saved to {report_path}")

# -----------------------------
# Save Confusion Matrix Plot
# -----------------------------
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"{best_model_name} - Confusion Matrix")
plt.tight_layout()

cm_path = f"reports/confusion_matrix_{timestamp}.png"
plt.savefig(cm_path)
plt.close()

print(f"📈 Confusion matrix saved to {cm_path}")

print("\n✅ Model training completed successfully.")
