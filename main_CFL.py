
import pandas as pd
from sklearn.preprocessing import LabelEncoder

print("🚀 Script started")

# =========================
# 1. LOAD FILE
# =========================
file_path = r"C:\Users\Asus\Downloads\CFL_External Data Pack_Phase1.xlsx"

df = pd.read_excel(
    file_path,
    sheet_name="Data Pack - Actual Bookings",
    header=2
)

print("✅ File loaded")
print("Shape:", df.shape)

# =========================
# 2. CLEAN COLUMN NAMES
# =========================
df.columns = df.columns.astype(str).str.strip()

# =========================
# 3. FIX IMPORTANT COLUMNS
# =========================
df.rename(columns={
    df.columns[0]: "Cost Rank",
    df.columns[1]: "product"
}, inplace=True)

# =========================
# 4. KEEP ONLY ACTUAL UNIT COLUMNS (CRITICAL FIX)
# =========================
# Columns 3 to 15 = ACTUAL UNITS only
df = df.iloc[:, :16]

print("Using columns:", df.columns)

# =========================
# 5. SELECT TIME COLUMNS
# =========================
time_cols = df.columns[3:16]

print("Time columns:", time_cols)

# =========================
# 6. FILTER DATA
# =========================
df_main = df[["Cost Rank", "product"] + list(time_cols)].copy()
df_main = df_main.dropna(subset=["product"])

# =========================
# 7. MELT TO LONG FORMAT
# =========================
df_long = df_main.melt(
    id_vars=["Cost Rank", "product"],
    var_name="time",
    value_name="demand"
)

# =========================
# 8. CLEAN DEMAND VALUES
# =========================
df_long["demand"] = pd.to_numeric(df_long["demand"], errors="coerce")

# =========================
# REMOVE INVALID DEMAND VALUES (FINAL FIX)
# =========================

# remove very small / invalid values
df_long = df_long[df_long["demand"] > 10]

# optional: remove extreme garbage (safety)
df_long = df_long[df_long["demand"] < 1_000_000]

# =========================
# 9. SORT
# =========================
df_long = df_long.sort_values(["product", "time"])

# =========================
# 10. CREATE FEATURES
# =========================
for lag in [1, 2, 3]:
    df_long[f"lag{lag}"] = df_long.groupby("product")["demand"].shift(lag)

df_long["rolling_mean_2"] = (
    df_long.groupby("product")["demand"]
    .shift(1)
    .rolling(2)
    .mean()
)

df_long["rolling_mean_4"] = (
    df_long.groupby("product")["demand"]
    .shift(1)
    .rolling(4)
    .mean()
)

df_long["growth"] = df_long["lag1"] - df_long["lag2"]

# =========================
# 11. ENCODE PRODUCT
# =========================
le = LabelEncoder()
df_long["product_id"] = le.fit_transform(df_long["product"])

# =========================
# 12. DROP NULLS
# =========================
df_long = df_long.dropna()

print("✅ After cleaning:", df_long.shape)

# =========================
# 13. SAVE FILE
# =========================
df_long.to_csv("processed_data.csv", index=False)

print("🎯 DONE — ML dataset ready")
print(df_long.head())

