#MODEL 2: DECISION TREE REGRESSOR (ETA Prediction)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_curve, auc
import seaborn as sns
import joblib, os


#STEP 1: Folder Setup

os.makedirs("trained_models", exist_ok=True)
os.makedirs("screenshots", exist_ok=True)


# STEP 2: Load Dataset

df = pd.read_csv("1_Raw_Dataset.csv")


#STEP 3: Create Realistic ETA Dataset (Safe & Realistic)

np.random.seed(42)

# Add real-world variation factors
df['traffic_intensity'] = np.random.uniform(0.5, 1.5, len(df))      # low traffic to heavy
df['driver_aggressiveness'] = np.random.uniform(0.8, 1.2, len(df))  # calm to fast drivers
df['road_type_factor'] = np.random.choice([0.9, 1.0, 1.1], len(df)) # road condition differences

# Fix and bound speed and distance values
df['speed_kmh'] = df['speed_kmh'].replace(0, np.nan).fillna(df['speed_kmh'].mean())
df['speed_kmh'] = np.clip(df['speed_kmh'], 5, 120)       # realistic driving speeds
df['remaining_km'] = np.clip(df['remaining_km'], 0.1, 50) # valid remaining distance

# Create realistic ETA (minutes)
df['eta_minutes'] = (
    (df['remaining_km'] / (df['speed_kmh'] * df['driver_aggressiveness'] / 60))
    * df['traffic_intensity'] * df['road_type_factor']
)

# Add random delays, nonlinear effects, and minor noise
df['eta_minutes'] += (
    np.random.normal(0, 2.0, len(df)) +            # ±2 min random delay
    np.sin(df['latitude'] * np.pi / 180) * 0.8 +   # spatial/geographic nonlinearity
    np.random.uniform(-1, 1, len(df)) * 0.5        # unpredictable driver reaction
)

# Clean invalid and extreme values
df = df.replace([np.inf, -np.inf], np.nan).dropna()
df = df[(df['eta_minutes'] > 0) & (df['eta_minutes'] < 200)]  # keep ETA 0–200 mins realistic

print("Realistic dataset ready with shape:", df.shape)
print(df[['remaining_km', 'speed_kmh', 'eta_minutes']].head())


#STEP 4: Data Inspection

print("\nDataset summary:")
print(df.describe())

plt.figure(figsize=(10,7))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()


# STEP 5: Prepare Features and Target

X = df[["latitude", "longitude", "speed_kmh", "distance_travelled_km",
        "remaining_km", "traffic_intensity", "driver_aggressiveness", "road_type_factor"]]
y = df["eta_minutes"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)


#STEP 6: Train Decision Tree Regressor

model_dt = DecisionTreeRegressor(max_depth=8, random_state=42)
model_dt.fit(X_train, y_train)
y_pred = model_dt.predict(X_test)


# STEP 7: Evaluate Model

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n DECISION TREE EVALUATION RESULTS:")
print(f"MAE: {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R²: {r2:.3f}")
print(f"Approx. Accuracy: {r2*100:.2f}%")


#STEP 8: Visualizations


plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred, color='orange', alpha=0.6)
plt.xlabel("Actual ETA (min)")
plt.ylabel("Predicted ETA (min)")
plt.title("Decision Tree - Actual vs Predicted ETA")
plt.grid(True)
plt.savefig("screenshots/decision_tree_actual_vs_predicted.png")
plt.show()


y_bin = (y_test < y_test.median()).astype(int)
y_pred_bin = (y_pred < np.median(y_pred)).astype(int)
fpr, tpr, _ = roc_curve(y_bin, y_pred_bin)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, color='orange', lw=2, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1],'--',color='gray')
plt.title("Decision Tree ROC–AUC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.savefig("screenshots/decision_tree_roc_auc.png")
plt.show()

joblib.dump(model_dt, "trained_models/decision_tree_model.pkl")
print("\n Model saved successfully at: trained_models/decision_tree_model.pkl")
