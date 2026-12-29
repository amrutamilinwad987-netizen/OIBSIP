import os
import numpy as np
import pandas as pd

FILE_PATH = "dirty_data.csv"  # Swap in your Kaggle CSV when ready

if os.path.exists(FILE_PATH):
    raw_df = pd.read_csv(FILE_PATH)
else:
    raw_df = pd.DataFrame({
        "customer_id": [101, 102, 103, 104, 105, 106, 107, 108, 102, 109, 110],
        "gender": ["Male", "male", "F", "female", "M", None, "FEMALE", "other", "male", "f", "Male"],
        "signup_date": [
            "2025-01-10", "10/02/2025", "2025/03/05", "invalid_date",
            "2025-05-19", "2025-06-01", None, "2025-07-14", "10/02/2025", "2025-08-22", "2025-09-30"
        ],
        "monthly_spend": ["$120.50", "250", "310.00", None, "490.25", "99999", "180.0", "210", "250", "-50", "275.5"],
        "age": [25, 34, None, 29, 41, 150, 22, 31, 34, -3, 28],
    })

df = raw_df.copy()
before = (len(df), int(df.isna().sum().sum()), int(df.duplicated().sum()))

df = df.drop_duplicates().copy()

gender_map = {"m": "Male", "male": "Male", "f": "Female", "female": "Female", "other": "Other"}
df["gender"] = df["gender"].astype("string").str.strip().str.lower().map(gender_map).fillna("Unknown").astype("category")

df["monthly_spend"] = pd.to_numeric(df["monthly_spend"].astype("string").str.replace(r"[^0-9.-]", "", regex=True), errors="coerce")
df.loc[df["monthly_spend"] < 0, "monthly_spend"] = np.nan

df["signup_date"] = pd.to_datetime(df["signup_date"], errors="coerce", format="mixed").ffill().bfill()

df["age"] = pd.to_numeric(df["age"], errors="coerce")
df.loc[(df["age"] < 0) | (df["age"] > 100), "age"] = np.nan

for col in ["monthly_spend", "age"]:
    df[col] = df[col].fillna(df[col].median())
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

df["customer_id"] = df["customer_id"].astype("string")

after = (len(df), int(df.isna().sum().sum()), int(df.duplicated().sum()))
print(pd.DataFrame({"Metric": ["Rows", "Nulls", "Duplicates"], "Before": before, "After": after}))

df.to_csv("cleaned_data.csv", index=False)
