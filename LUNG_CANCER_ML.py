import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ---------------------------------------------------------
# 1. Load Data & Basic Inspection
# ---------------------------------------------------------
df = pd.read_csv('cancer patient data sets.csv')

# Drop irrelevant ID columns
df = df.drop(columns=['index', 'Patient Id'])

# Check for null values (Important Step)
print("--- Checking for Missing Values ---")
print(df.isnull().sum())
print("\n--- Data Info ---")
print(df.info())

# ---------------------------------------------------------
# 2. "Impressive" Visualizations (EDA)
# ---------------------------------------------------------

# Plot 1: Target Variable Distribution
plt.figure(figsize=(8, 5))
sns.countplot(x='Level', data=df, order=['Low', 'Medium', 'High'], palette='viridis')
plt.title('Distribution of Lung Cancer Risk Levels')
plt.xlabel('Risk Level')
plt.ylabel('Patient Count')
plt.show()

# Plot 2: Correlation Heatmap
# (We map 'Level' to numbers just for this plot)
df_corr = df.copy()
df_corr['Level'] = df_corr['Level'].map({'Low': 0, 'Medium': 1, 'High': 2})

plt.figure(figsize=(14, 10))
sns.heatmap(df_corr.corr(), annot=True, fmt='.1f', cmap='coolwarm', linewidths=0.5)
plt.title('Feature Correlation Matrix')
plt.show()

# ---------------------------------------------------------
# 3. Model Training (Random Forest)
# ---------------------------------------------------------
X = df.drop(columns=['Level'])
y = df['Level']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# ---------------------------------------------------------
# 4. Advanced Evaluation
# ---------------------------------------------------------
print("\n--- Model Accuracy ---")
print(f"Accuracy Score: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# Plot 3: Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred, labels=['Low', 'Medium', 'High'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Low', 'Medium', 'High'], 
            yticklabels=['Low', 'Medium', 'High'])
plt.title('Confusion Matrix: Actual vs Predicted')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.show()

# Plot 4: Feature Importance
# This shows which factors drive the prediction the most
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]
feature_names = X.columns

plt.figure(figsize=(12, 6))
plt.title("Top Predictors of Lung Cancer Risk")
plt.bar(range(X.shape[1]), importances[indices], align="center", color='teal')
plt.xticks(range(X.shape[1]), feature_names[indices], rotation=90)
plt.tight_layout()
plt.show()
model.fit(X_train, y_train)
# Save the trained model

import joblib

# Save trained model
joblib.dump(model, "lung_cancer_model.pkl")

print("Model saved as lung_cancer_model.pkl")

joblib.dump(list(X.columns), "feature_columns.pkl")
print("Feature columns saved as feature_columns.pkl")