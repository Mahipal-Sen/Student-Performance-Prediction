import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Load Dataset
df = pd.read_csv("student_scores.csv")
print("Dataset Loaded Successfully")
print(df.head())

# Features & Label
X = df[['study_hours', 'attendance', 'assignments_completed', 'internal_marks']]
y = df['final_marks']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\nModel Evaluation:")
print("R2 Score:", r2)
print("RMSE:", rmse)

# Feature Importance
importances = model.feature_importances_
features = X.columns

plt.figure(figsize=(6,4))
plt.bar(features, importances)
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.show()

# Single Prediction Example
sample_input = [[6, 80, 7, 65]]
predicted_score = model.predict(sample_input)

print("\nPredicted Score for sample student:", predicted_score[0])
