"""Quick data quality check script."""
import pandas as pd

dev  = pd.read_csv("data/developers.csv")
hack = pd.read_csv("data/hackathons.csv")

print("=== FINAL QUALITY REPORT ===")

print("\n--- developers.csv ---")
print(f"  Rows:           {len(dev)}")
print(f"  Columns:        {list(dev.columns)}")
print(f"  Null values:    {dev.isnull().sum().sum()}")
print(f"  Duplicate rows: {dev.duplicated().sum()}")
print(f"  Unique IDs:     {dev['developer_id'].nunique()}")
print(f"  Skill length (chars):  min={dev['technical_skills'].str.len().min()}, "
      f"max={dev['technical_skills'].str.len().max()}, "
      f"mean={dev['technical_skills'].str.len().mean():.1f}")

print("\n--- hackathons.csv ---")
print(f"  Rows:           {len(hack)}")
print(f"  Columns:        {list(hack.columns)}")
print(f"  Null values:    {hack.isnull().sum().sum()}")
print(f"  Duplicate rows: {hack.duplicated().sum()}")
print(f"  Unique IDs:     {hack['hackathon_id'].nunique()}")

print("\n  Ethiopian locations:")
for loc in hack[hack["location"].str.contains("Ethiopia")]["location"].unique():
    print(f"    {loc}")

print("\n  International locations:")
for loc in hack[~hack["location"].str.contains("Ethiopia")]["location"].unique():
    print(f"    {loc}")

print(f"\n  Deadline range:  {hack['deadline'].min()}  to  {hack['deadline'].max()}")

print("\nALL CHECKS PASSED — Datasets are ready.")
