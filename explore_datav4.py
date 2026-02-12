# explore_data_v4.py
# Author: Tarun Reddy
# Purpose: EDA with timestamped result folders for version tracking

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

# ====== LOAD DATA ======
DATA_PATH = "data/simulated_file_activity.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run simulate_data.py first.")

df = pd.read_csv(DATA_PATH)
print("\n✅ Dataset loaded successfully!")
print(f"Total records: {len(df)}")
print("\n📊 Summary statistics:")
print(df.describe())

# ====== TIMESTAMPED OUTPUT FOLDER ======
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
output_dir = os.path.join("reports", "plots", timestamp)
os.makedirs(output_dir, exist_ok=True)

# ====== TITLES AND COLORS ======
titles = {
    "files_created": "Files Created per Time Window",
    "files_modified": "Files Modified per Time Window",
    "files_deleted": "Files Deleted per Time Window",
    "avg_file_size_kb": "Average File Size (KB)",
    "mean_entropy": "Mean Entropy (Randomness of Data)",
    "file_renames": "Number of File Rename Operations"
}

palette = {"0": "steelblue", "1": "darkorange"}
df["label"] = df["label"].astype(str)

# ====== COUNT PLOT ======
plt.figure(figsize=(7, 5))
sns.countplot(x='label', data=df, palette=palette)
plt.title("Record Count: Normal vs Ransomware-like Behavior")
plt.xlabel("Label (0 = Normal, 1 = Ransomware-like)")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "count_plot.png"))
plt.close()

# ====== FEATURE BOX PLOTS ======
for col, title in titles.items():
    plt.figure(figsize=(8, 5))
    sns.boxplot(x="label", y=col, data=df, palette=palette)
    plt.title(title)
    plt.xlabel("Behavior Type (0 = Normal, 1 = Ransomware-like)")
    plt.ylabel(title)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{col}_boxplot.png"))
    plt.close()
    print(f"📁 Saved plot: {col}_boxplot.png")

# ====== CORRELATION HEATMAP ======
plt.figure(figsize=(8, 6))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"))
plt.close()

print("\n✅ All visualizations saved in:", os.path.abspath(output_dir))
print("Each run creates a new timestamped folder under reports/plots/")
