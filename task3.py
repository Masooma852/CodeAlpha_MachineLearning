# Disease Prediction Using Heart Disease Dataset

# Install if needed:
# pip install pandas numpy scikit-learn matplotlib seaborn xgboost

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# Load Dataset
# =========================
df = pd.read_csv("heart.csv")
print(df.columns.tolist())

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# =========================
# Features and Target
# =========================
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]


# Convert categorical columns to numbers
X = pd.get_dummies(X, drop_first=True)

# =========================
# Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# =========================
# Feature Scaling
# =========================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# Logistic Regression
# =========================
lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_acc = accuracy_score(y_test, lr_pred)

# =========================
# Support Vector Machine
# =========================
svm_model = SVC()

svm_model.fit(X_train, y_train)

svm_pred = svm_model.predict(X_test)

svm_acc = accuracy_score(y_test, svm_pred)

# =========================
# Random Forest
# =========================
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)

# =========================
# XGBoost
# =========================
xgb_model = XGBClassifier(
    eval_metric='logloss',
    random_state=42
)

xgb_model.fit(X_train, y_train)

xgb_pred = xgb_model.predict(X_test)

xgb_acc = accuracy_score(y_test, xgb_pred)

# =========================
# Accuracy Comparison
# =========================
print("\nModel Accuracies")
print("-" * 30)
print("Logistic Regression :", round(lr_acc * 100, 2), "%")
print("SVM                 :", round(svm_acc * 100, 2), "%")
print("Random Forest       :", round(rf_acc * 100, 2), "%")
print("XGBoost             :", round(xgb_acc * 100, 2), "%")

# =========================
# Best Model
# =========================
accuracies = {
    "Logistic Regression": lr_acc,
    "SVM": svm_acc,
    "Random Forest": rf_acc,
    "XGBoost": xgb_acc
}

best_model = max(accuracies, key=accuracies.get)

print("\nBest Model:", best_model)

# =========================
# Classification Report
# =========================
print("\nClassification Report (Best Model)")
print("-" * 40)

if best_model == "Logistic Regression":
    print(classification_report(y_test, lr_pred))
    cm = confusion_matrix(y_test, lr_pred)

elif best_model == "SVM":
    print(classification_report(y_test, svm_pred))
    cm = confusion_matrix(y_test, svm_pred)

elif best_model == "Random Forest":
    print(classification_report(y_test, rf_pred))
    cm = confusion_matrix(y_test, rf_pred)

else:
    print(classification_report(y_test, xgb_pred))
    cm = confusion_matrix(y_test, xgb_pred)

# =========================
# Confusion Matrix
# =========================
plt.figure(figsize=(6,4))
sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap='Blues')

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# =========================
# Accuracy Bar Chart
# =========================
models = list(accuracies.keys())
scores = [x * 100 for x in accuracies.values()]

plt.figure(figsize=(8,5))
plt.bar(models, scores)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.xticks(rotation=15)

for i, v in enumerate(scores):
    plt.text(i, v + 0.5, f"{v:.2f}%")

plt.show()
