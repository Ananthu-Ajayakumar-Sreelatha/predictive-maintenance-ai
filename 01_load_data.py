# ============================================
# PHASE 1 — Load and Understand the Data
# ============================================

import pandas as pd

# Column names for the dataset
column_names = [
    'engine_id', 'cycle',
    'setting_1', 'setting_2', 'setting_3',
    's1', 's2', 's3', 's4', 's5',
    's6', 's7', 's8', 's9', 's10',
    's11', 's12', 's13', 's14', 's15',
    's16', 's17', 's18', 's19', 's20', 's21'
]

# sep='\s+' handles multiple spaces between columns
# engine_parser handles mixed data types
df = pd.read_csv(
    'train_FD001.txt',
    sep='\s+',
    header=None,
    names=column_names,
    engine='python'
)

# Drop the last 2 columns which are empty/junk
df = df.iloc[:, :26]
df.columns = column_names

# Preview the data
print("Shape of data:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nBasic statistics:")
print(df.describe())
print("\nNumber of unique engines:", df['engine_id'].nunique())
print("Max cycles recorded:", df['cycle'].max())