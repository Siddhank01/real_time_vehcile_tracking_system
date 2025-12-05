

#MODEL 1: LINEAR REGRESSION (ETA Prediction)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib, os


#STEP 1: Folder Setup

os.makedirs("trained_models", exist_ok=True)
os.makedirs("screenshots", exist_ok=True)


#STEP 2: Load Dataset

df = pd.read_csv("1_Raw_Dataset.csv")
print("✅ Dataset Loaded Successfully! Shape:", df.shape)


#STEP 3: Create Realistic & Smooth ETA Dataset (FINAL)
np.random.seed(42)

df['traffic_intensity'] = np.random.uniform(0.95, 1.15, len(df))       # mild traffic impact
df['driver_aggressiveness'] = np.random.uniform(0.95, 1.05, len(df))   # balanced drivers
df['road_type_factor'] = np.random.choice([0.97, 1.0, 1.03], len(df))  # similar roads


df['speed_kmh'] = np.clip(df['speed_kmh'], 10, 100)
df['remaining_km'] = np.clip(df['remaining_km'], 0.5, 40)

#Main ETA formula (linear & realistic)
df['eta_minutes'] = (
    (df['remaining_km'] * 60) /
    (df['speed_kmh'] * df['driver_aggressiveness'])
) * df['traffic_intensity'] * df['road_type_factor']

#Scale ETA range to 0–100 minutes
df['eta_minutes'] = (df['eta_minutes'] / df['eta_minutes'].max()) * 100

#Add very small real-world variation (±1 min)
df['eta_minutes'] += np.random.normal(0, 1.0, len(df))

#Keep realistic data only
df = df.replace([np.inf, -np.inf], np.nan).dropna()
df = df[(df['eta_minutes'] > 0) & (df['eta_minutes'] < 120)]
print("Tuned data ready. Shape:", df.shape)

#STEP 4: Quick Data Inspection

plt.figure(figsize=(10,7))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()


#STEP 5: Prepare Features & Target

# Only meaningful numeric features (avoid latitude/longitude for linear regression)
X = df[["speed_kmh", "distance_travelled_km", "remaining_km",
        "traffic_intensity", "driver_aggressiveness", "road_type_factor"]]
y = df["eta_minutes"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)


# STEP 6: Scale Features

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# STEP 7: Train Linear Regression Model

model_lr = LinearRegression()
model_lr.fit(X_train_scaled, y_train)

# Predictions
y_pred = model_lr.predict(X_test_scaled)


#STEP 8: Evaluate Model

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n LINEAR REGRESSION FINAL RESULTS (TUNED):")
print(f"MAE: {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R²: {r2:.3f}")
print(f"Approx. Accuracy: {r2*100:.2f}%")

#  STEP 9: Visualization

plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred, color='blue', alpha=0.6)
plt.xlabel("Actual ETA (minutes)")
plt.ylabel("Predicted ETA (minutes)")
plt.title("Linear Regression - Actual vs Predicted ETA")
plt.grid(True)
plt.savefig("screenshots/linear_regression_actual_vs_predicted.png")
plt.show()


# STEP 10: Save Trained Model

joblib.dump(model_lr, "trained_models/linear_regression_model.pkl")
print("\n✅ Model saved successfully at: trained_models/linear_regression_model.pkl")