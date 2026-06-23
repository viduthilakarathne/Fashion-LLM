"""
Dataset Analysis Script — Run standalone to inspect the dataset.
"""
import sys
import os
# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
products = pd.read_csv(BASE / "products.csv").fillna("")
outfits  = pd.read_csv(BASE / "outfits.csv").fillna("")

sep = "=" * 60
print(sep)
print("  DARE XAI - FASHION DATASET ANALYSIS")
print(sep)

print(f"\nProducts: {len(products)} rows x {len(products.columns)} columns")
print(f"Outfits : {len(outfits)} rows x {len(outfits.columns)} columns")

print("\n-- By Gender --")
print(products["gender"].value_counts().to_string())

print("\n-- By Occasion --")
print(products["occasion"].value_counts().to_string())

print("\n-- By Wear Type --")
print(products["wear_type"].value_counts().to_string())

print("\n-- By Category (top 15) --")
print(products["category"].value_counts().head(15).to_string())

print("\n-- By Brand (top 10) --")
print(products["brand"].value_counts().head(10).to_string())

prices = products["price_inr"].replace("", np.nan).astype(float).dropna()
print("\n-- Price (INR) --")
print(f"  Min:    Rs {prices.min():.0f}")
print(f"  Max:    Rs {prices.max():.0f}")
print(f"  Mean:   Rs {prices.mean():.0f}")
print(f"  Median: Rs {prices.median():.0f}")

print("\n-- Rating coverage --")
has_rating = (products["rating"] != "").sum()
print(f"  Products with rating: {has_rating}/{len(products)} ({has_rating/len(products)*100:.0f}%)")

print("\n-- Outfit occasions --")
print(outfits["occasion"].value_counts().to_string())

print("\n-- Data quality (missing values) --")
missing = products.replace("", np.nan).isnull().sum()
missing_only = missing[missing > 0]
if len(missing_only):
    print(missing_only.to_string())
else:
    print("  No missing values found")

print("\n-- Image files --")
images_dir = BASE / "images"
total_imgs = sum(1 for _ in images_dir.rglob("*.jpg")) if images_dir.exists() else 0
print(f"  Total images found: {total_imgs}")
print(sep)
