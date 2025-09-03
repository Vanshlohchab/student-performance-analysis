# Task1: Student Performance Data Analysis (script version)
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path("D:/New folder 1 vs/python/python basics 1/task1.py")   # change this to your project folder if needed
ZIP_PATH = DATA_DIR / 'student.zip'
OUTPUT_CSV = DATA_DIR / 'clean_student_mat.csv'

# 1. Extract and load
with zipfile.ZipFile(ZIP_PATH, 'r') as z:
    z.extractall(DATA_DIR)
csv_candidates = [p for p in DATA_DIR.glob("**/*") if p.is_file() and 'student' in p.name.lower() and p.name.lower().endswith('.csv')]
csv_path = csv_candidates[0]
df = pd.read_csv(csv_path, sep=',')

# 2. Exploration
print('Shape:', df.shape)
print(df.head())
print('Missing:\n', df.isnull().sum())
print('Dtypes:\n', df.dtypes)

# 3. Cleaning
df = df.drop_duplicates()
if 'study time' in df.columns:
    df = df.rename(columns={'study time': 'studytime'})
# numeric -> median, categorical -> mode
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
for c in num_cols:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].median())
for c in cat_cols:
    if df[c].isna().any():
        mode = df[c].mode(dropna=True)
        df[c] = df[c].fillna(mode.iloc[0] if len(mode)>0 else 'Unknown')
print("Any NA left?", df.isna().any().any())

# 4. Analysis questions
avg_g3 = df['G3'].mean()
count_above_15 = (df['G3'] > 15).sum()
print("Average G3:", round(avg_g3,2))
print("Count of G3 > 15:", int(count_above_15))

if 'studytime' in df.columns:
    corr_studytime_g3 = df[['studytime','G3']].corr().loc['studytime','G3']
    print("Correlation (studytime vs G3):", corr_studytime_g3)
else:
    print("Column 'studytime' not found.")

if 'sex' in df.columns:
    print("Average G3 by gender:\n", df.groupby('sex')['G3'].mean())

# 5. Visualization (matplotlib only)
plt.hist(df['G3'], bins=10, edgecolor='black')
plt.title('Histogram of Final Grades (G3)')
plt.xlabel('G3'); plt.ylabel('Frequency')
plt.show()

# Scatter: studytime vs G3
if 'studytime' in df.columns:
    plt.figure(figsize=(7,4))
    plt.scatter(df['studytime'], df['G3'])
    plt.title('Study Time vs Final Grade (G3)')
    plt.xlabel('Study Time (ordinal 1–4)')
    plt.ylabel('G3')
    plt.xticks([1,2,3,4])   # studytime values are 1–4
    plt.grid(True, alpha=0.2)
    plt.show()
else:
    print("Column 'studytime' not found in dataset.")

# Bar chart: average G3 by gender
if 'sex' in df.columns:
    avg_by_gender = df.groupby('sex')['G3'].mean()
    plt.figure(figsize=(5,4))
    plt.bar(avg_by_gender.index.astype(str), avg_by_gender.values, color=['skyblue','lightcoral'])
    plt.title('Average Final Grade (G3) by Gender')
    plt.xlabel('Gender')
    plt.ylabel('Average G3')

    # Label bars with values
    for i, v in enumerate(avg_by_gender.values):
        plt.text(i, v + 0.2, f"{v:.2f}", ha='center', fontweight='bold')

    plt.ylim(0, max(avg_by_gender.values)*1.2)
    plt.show()
else:
    print("Column 'sex' not found in dataset.")

# 6. Save cleaned CSV
df.to_csv(OUTPUT_CSV, index=False)
print("Saved cleaned CSV to", OUTPUT_CSV)
