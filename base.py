# ============================================
# HEART DISEASE PREDICTION USING KNN
# ============================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ============================================
# Load Dataset
# ============================================

df = pd.read_csv("heart.csv")

print(df.head())

# ============================================
# Correlation Heatmap
# ============================================

plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ============================================
# Correlation with Target
# ============================================

target_corr = df.corr()["target"].sort_values(ascending=False)

print("\nCorrelation with Target\n")
print(target_corr)

# ============================================
# Remove Low Correlated Features
# ============================================

columns_to_drop = ["fbs", "chol", "trestbps", "restecg"]

df_cleaned = df.drop(columns=columns_to_drop)

print("\nRemaining Features")
print(df_cleaned.columns)

# ============================================
# Features & Target
# ============================================

X = df_cleaned.drop("target", axis=1)
y = df_cleaned["target"]

# ============================================
# Train Test Split
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================================
# Feature Scaling
# ============================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ============================================
# Find Best K
# ============================================

k_values = []
accuracies = []

best_accuracy = 0
best_k = 1

print("\nAccuracy for Different K Values\n")

for k in range(1, 21, 2):

    model = KNeighborsClassifier(n_neighbors=k)

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)

    k_values.append(k)
    accuracies.append(accuracy)

    print(f"K = {k}  Accuracy = {accuracy:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_k = k

print("\nBest K :", best_k)
print("Best Accuracy :", round(best_accuracy,4))

# ============================================
# Plot Accuracy vs K
# ============================================

plt.figure(figsize=(8,5))
plt.plot(k_values, accuracies, marker='o')
plt.xlabel("K Value")
plt.ylabel("Accuracy")
plt.title("Accuracy vs K")
plt.grid(True)
plt.show()

# ============================================
# Train Final Model
# ============================================

model = KNeighborsClassifier(n_neighbors=best_k)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ============================================
# Model Evaluation
# ============================================

print("\nFinal Model Accuracy")
print(round(accuracy_score(y_test, y_pred),4))

print("\nClassification Report\n")

print(classification_report(y_test, y_pred))

# ============================================
# Confusion Matrix
# ============================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap='Blues')

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# ============================================
# Compare with Original Dataset
# ============================================

print("\nComparing with Original Dataset\n")

X_original = df.drop("target", axis=1)
y_original = df["target"]

X_train_org, X_test_org, y_train_org, y_test_org = train_test_split(
    X_original,
    y_original,
    test_size=0.2,
    random_state=42
)

scaler_org = StandardScaler()

X_train_org = scaler_org.fit_transform(X_train_org)
X_test_org = scaler_org.transform(X_test_org)

model_original = KNeighborsClassifier(n_neighbors=best_k)

model_original.fit(X_train_org, y_train_org)

y_pred_org = model_original.predict(X_test_org)

original_accuracy = accuracy_score(y_test_org, y_pred_org)

print("Original Dataset Accuracy :", round(original_accuracy,4))
print("Reduced Dataset Accuracy  :", round(best_accuracy,4))

# ============================================
# Save Model
# ============================================

joblib.dump(model, "heart_knn_model.pkl")
joblib.dump(scaler, "heart_scaler.pkl")

print("\nModel Saved Successfully!")