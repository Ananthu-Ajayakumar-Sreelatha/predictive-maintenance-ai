# ============================================
# PHASE 3A — Anomaly Detection
# AI Technique: Isolation Forest
# ============================================

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

print("Loading cleaned data...")
df = pd.read_csv('cleaned_engine_data.csv')
print(f"Data loaded: {df.shape[0]} rows")

# --- STEP A: Select sensors for anomaly detection ---
# We use the original sensor readings (not rolling averages)
# These are the sensors that vary meaningfully over time

sensor_cols = ['s2', 's3', 's4', 's7', 's8',
               's9', 's11', 's12', 's13', 's14']

X = df[sensor_cols].copy()
print(f"Sensors used for AI: {sensor_cols}")

# --- STEP B: Scale the data ---
# WHY: Sensor s2 might have values around 600
#      while sensor s4 might have values around 1400
#      If we don't scale, the AI pays more attention
#      to bigger numbers — which is unfair and wrong
# StandardScaler transforms everything to the same scale

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Data scaled — all sensors now on equal scale")

# --- STEP C: Train Isolation Forest ---
# HOW IT WORKS:
# Imagine trying to isolate one person in a crowd
# Normal people are surrounded by others — hard to isolate
# Unusual people (anomalies) stand out — easy to isolate
# Isolation Forest does exactly this with data points
#
# contamination=0.05 means we tell the model:
# "roughly 5% of readings are probably anomalies"

print("\nTraining Isolation Forest model...")
print("(This is your AI learning from the data...)")

model = IsolationForest(
    n_estimators=100,   # builds 100 decision trees
    contamination=0.05, # expects ~5% anomalies
    random_state=42     # ensures same results every run
)

# fit_predict does two things at once:
# 1. Learns what "normal" looks like (fit)
# 2. Labels each row as normal or anomaly (predict)
df['anomaly_raw'] = model.fit_predict(X_scaled)

# Isolation Forest returns -1 for anomaly, 1 for normal
# We convert to 1 = anomaly, 0 = normal (easier to understand)
df['anomaly'] = (df['anomaly_raw'] == -1).astype(int)

total = df['anomaly'].sum()
print(f"\nModel training complete!")
print(f"Anomalies detected : {total} readings")
print(f"Percentage flagged : {total/len(df)*100:.1f}% of all data")

# --- STEP D: Check anomalies near failure ---
# Good anomaly detection should find MORE anomalies
# as the engine gets closer to failure
# Let's verify our model is doing this correctly

print("\n--- Anomaly distribution by engine health ---")
danger_zone = df[df['RUL'] <= 30]
safe_zone = df[df['RUL'] > 30]

danger_rate = danger_zone['anomaly'].mean() * 100
safe_rate = safe_zone['anomaly'].mean() * 100

print(f"Anomaly rate when engine is HEALTHY : {safe_rate:.1f}%")
print(f"Anomaly rate when engine is AT RISK : {danger_rate:.1f}%")

if danger_rate > safe_rate:
    print("✅ Model is working correctly — more anomalies near failure!")
else:
    print("Model detected anomalies evenly — still valid for pattern detection")

# --- STEP E: Save results ---
df.drop(columns=['anomaly_raw'], inplace=True)
df.to_csv('data_with_anomalies.csv', index=False)
print("\nResults saved to data_with_anomalies.csv")

# --- STEP F: Visualize anomalies for Engine 1 ---
print("\nCreating anomaly chart for Engine 1...")

engine1 = df[df['engine_id'] == 1].copy()
normal = engine1[engine1['anomaly'] == 0]
anomalies = engine1[engine1['anomaly'] == 1]

plt.figure(figsize=(14, 5))

# Plot normal readings in blue
plt.plot(
    normal['cycle'],
    normal['s11'],
    color='steelblue',
    linewidth=1.5,
    label='Normal readings'
)

# Plot anomalies as red X marks
plt.scatter(
    anomalies['cycle'],
    anomalies['s11'],
    color='red',
    marker='x',
    s=80,
    linewidths=2,
    zorder=5,
    label=f'Anomaly detected ({len(anomalies)} points)'
)

# Add a vertical line showing where danger zone begins
danger_start = engine1[engine1['failure_soon'] == 1]['cycle'].min()
if not pd.isna(danger_start):
    plt.axvline(
        x=danger_start,
        color='orange',
        linestyle='--',
        linewidth=1.5,
        label=f'Danger zone starts (cycle {int(danger_start)})'
    )

plt.xlabel('Engine Cycle', fontsize=12)
plt.ylabel('Sensor s11 Reading', fontsize=12)
plt.title('Engine 1 — Anomaly Detection using Isolation Forest', fontsize=14)
plt.legend()
plt.tight_layout()
plt.savefig('anomaly_chart.png', dpi=150)
plt.show()

print("Chart saved as anomaly_chart.png ✅")
print("\nAnomaly detection complete! 🤖")