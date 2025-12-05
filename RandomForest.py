import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_curve, auc
import seaborn as sns
import joblib, os


os.makedirs("trained_models", exist_ok=True)
os.makedirs("screenshots", exist_ok=True)


#STEP 1: Load Dataset
df = pd.read_csv("1_Raw_Dataset.csv")


#STEP 2: Create Realistic & Challenging ETA Dataset
np.random.seed(42)

# Add realistic environment features
df['traffic_intensity'] = np.random.uniform(0.4, 1.8, len(df))       # 0.4 = empty roads, 1.8 = heavy jams
df['driver_aggressiveness'] = np.random.uniform(0.7, 1.3, len(df))   # aggressive to slow driver
df['road_type_factor'] = np.random.choice([0.85, 1.0, 1.2], len(df)) # smooth vs bumpy roads
df['weather_factor'] = np.random.choice([0.9, 1.0, 1.1, 1.2], len(df)) # clear, rain, fog conditions

# Prevent zero/invalid speed
df['speed_kmh'] = df['speed_kmh'].replace(0, np.nan).fillna(df['speed_kmh'].mean())
df['speed_kmh'] = np.clip(df['speed_kmh'], 5, 120)
df['remaining_km'] = np.clip(df['remaining_km'], 0.1, 60)  # limit distance to 60 km

#Realistic ETA Formula
df['eta_minutes'] = (
    (df['remaining_km'] / (df['speed_kmh'] * df['driver_aggressiveness'] / 60))
    * df['traffic_intensity'] * df['road_type_factor'] * df['weather_factor']
)

#Add random delays and nonlinearities
df['eta_minutes'] += (
    np.random.normal(0, 4.0, len(df)) +          # ±4 min delay (traffic/weather)
    np.sin(df['longitude'] * np.pi / 180) * 1.2 +# geographic variation
    np.random.uniform(-1, 1, len(df)) * 1.5      # unpredictable driver/time delays
)

#Clean invalid or extreme values
df = df.replace([np.inf, -np.inf], np.nan).dropna()
df = df[(df['eta_minutes'] > 0) & (df['eta_minutes'] < 300)] 

print("Realistic dataset prepared successfully!")
print(df[['remaining_km', 'speed_kmh', 'eta_minutes']].head())


#STEP 4: Inspect Dataset
plt.figure(figsize=(10,7))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# STEP 5: Prepare Features & Target
X = df[["latitude", "longitude", "speed_kmh", "distance_travelled_km",
        "remaining_km", "traffic_intensity", "driver_aggressiveness",
        "road_type_factor", "weather_factor"]]
y = df["eta_minutes"]

# Split dataset (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

# STEP 6: Train Random Forest Regressor
model_rf = RandomForestRegressor(
    n_estimators=150,          # more trees = stable results
    max_depth=12,              # restrict depth to avoid overfitting
    min_samples_split=5,
    min_samples_leaf=4,
    random_state=42
)
model_rf.fit(X_train, y_train)

# Predict
y_pred = model_rf.predict(X_test)

#STEP 7: Evaluate Model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n RANDOM FOREST EVALUATION RESULTS:")
print(f"MAE: {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R²: {r2:.3f}")
print(f"Approx. Accuracy: {r2*100:.2f}%")


#STEP 7.1: Evaluate Training Performance
y_train_pred = model_rf.predict(X_train)
r2_train = r2_score(y_train, y_train_pred)
print(f"Training Accuracy (R²): {r2_train*100:.2f}%")

#STEP 8: Visualization

#Actual vs Predicted
plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred, color='green', alpha=0.6)
plt.xlabel("Actual ETA (min)")
plt.ylabel("Predicted ETA (min)")
plt.title("Random Forest - Actual vs Predicted ETA")
plt.grid(True)
plt.savefig("screenshots/random_forest_actual_vs_predicted.png")
plt.show()

#ROC–AUC Curve
y_bin = (y_test < y_test.median()).astype(int)
y_pred_bin = (y_pred < np.median(y_pred)).astype(int)
fpr, tpr, _ = roc_curve(y_bin, y_pred_bin)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, color='green', lw=2, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1],'--',color='gray')
plt.title("Random Forest ROC–AUC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.savefig("screenshots/random_forest_roc_auc.png")
plt.show()


#STEP 9: Save Trained Model
joblib.dump(model_rf, "trained_models/random_forest_model.pkl")
print("\n Model saved successfully at: trained_models/random_forest_model.pkl")
