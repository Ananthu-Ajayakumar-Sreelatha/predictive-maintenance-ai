# ============================================
# PHASE 2 — Data Pipeline
# ============================================

import pandas as pd
import numpy as np

print("Loading raw data...")

# --- STEP A: Load raw data ---
column_names = [
    'engine_id', 'cycle',
    'setting_1', 'setting_2', 'setting_3',
    's1', 's2', 's3', 's4', 's5',
    's6', 's7', 's8', 's9', 's10',
    's11', 's12', 's13', 's14', 's15',
    's16', 's17', 's18', 's19', 's20', 's21'
]

df = pd.read_csv(
    'train_FD001.txt',
    sep='\s+',
    header=None,
    names=column_names,
    engine='python'
)

df = df.iloc[:, :26]
df.columns = column_names

print(f"Raw data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# --- STEP B: Calculate RUL (Remaining Useful Life) ---
# RUL = how many cycles are LEFT before the engine fails
# Example: if engine ran 200 cycles total and we are at cycle 150
# then RUL = 200 - 150 = 50 cycles remaining

max_cycles = df.groupby('engine_id')['cycle'].max().reset_index()
max_cycles.columns = ['engine_id', 'max_cycle']

df = df.merge(max_cycles, on='engine_id')
df['RUL'] = df['max_cycle'] - df['cycle']
df.drop(columns=['max_cycle'], inplace=True)

print("RUL (Remaining Useful Life) calculated")
print(f"Sample RUL values: {df['RUL'].head(5).tolist()}")

# --- STEP C: Select the most informative sensors ---
# Some sensors stay completely flat — they give us no useful information
# We keep only the sensors that actually change over time

useful_sensors = [
    's2', 's3', 's4', 's7', 's8',
    's9', 's11', 's12', 's13', 's14', 's15', 's17'
]

keep_cols = ['engine_id', 'cycle', 'RUL'] + useful_sensors
df = df[keep_cols]

print(f"Sensors kept: {useful_sensors}")

# --- STEP D: Add rolling averages ---
# Raw sensor data is noisy — small random fluctuations every cycle
# Rolling average smooths this out by averaging the last 5 readings
# This is standard feature engineering in time-series projects

for sensor in useful_sensors:
    df[f'{sensor}_rolling'] = (
        df.groupby('engine_id')[sensor]
        .transform(lambda x: x.rolling(window=5, min_periods=1).mean())
    )

print("Rolling averages added for all sensors")

# --- STEP E: Add failure flag ---
# Any engine within 30 cycles of failure is marked as "at risk"
# This becomes our AI target label later

df['failure_soon'] = (df['RUL'] <= 30).astype(int)

at_risk = df['failure_soon'].sum()
print(f"Rows flagged as at risk: {at_risk} ({at_risk/len(df)*100:.1f}% of data)")

# --- STEP F: Save cleaned data ---
df.to_csv('cleaned_engine_data.csv', index=False)

print("\n--- Pipeline Summary ---")
print(f"Total rows    : {df.shape[0]}")
print(f"Total columns : {df.shape[1]}")
print(f"Engines       : {df['engine_id'].nunique()}")
print(f"Avg RUL       : {df['RUL'].mean():.1f} cycles")
print("\nPipeline complete! Saved to cleaned_engine_data.csv ✅")