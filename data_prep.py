import os
import re
import numpy as np
import pandas as pd

# =========================
# CONFIG
# =========================
DATA_PATH = os.getenv("NEPAL_WEATHER_DATASET", "Datasets.xlsx")
OUT_DIR = "data"
OUT_CSV = os.path.join(OUT_DIR, "master_station_month_clean.csv")


# =========================
# HELPERS
# =========================
def clean_colnames(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df.columns = [re.sub(r"\s+", "_", c) for c in df.columns]
    df.columns = [re.sub(r"[^A-Za-z0-9_]+", "", c) for c in df.columns]
    return df


def replace_missing_tokens(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    missing_tokens = ["-", "—", "–", "NA", "N/A", "n/a", "", " "]
    return df.replace(missing_tokens, np.nan)


def month_to_number(x):
    if pd.isna(x):
        return np.nan

    if isinstance(x, (int, float, np.integer, np.floating)) and not pd.isna(x):
        m = int(x)
        return m if 1 <= m <= 12 else np.nan

    s = str(x).strip()
    if s.isdigit():
        m = int(s)
        return m if 1 <= m <= 12 else np.nan

    # Full month name
    try:
        return pd.to_datetime(s, format="%B", errors="raise").month
    except Exception:
        pass

    # Short month name
    try:
        return pd.to_datetime(s, format="%b", errors="raise").month
    except Exception:
        return np.nan


def coerce_numeric(df: pd.DataFrame, cols):
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def standardize_station(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Station" in df.columns:
        df["Station"] = (
            df["Station"].astype(str)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )
        df.loc[df["Station"].isin(["nan", "None"]), "Station"] = np.nan
    return df


def zscore(s: pd.Series) -> pd.Series:
    mu = s.mean(skipna=True)
    sd = s.std(skipna=True)
    if sd == 0 or pd.isna(sd):
        return s * 0
    return (s - mu) / sd


def build_master_from_excel(data_path: str) -> pd.DataFrame:
    sheets = pd.read_excel(data_path, sheet_name=None, engine="openpyxl")

    dfs = []
    for sh, df_sh in sheets.items():
        tmp = df_sh.copy()
        tmp["sheet_name"] = sh
        dfs.append(tmp)

    df_raw = pd.concat(dfs, ignore_index=True)

    df = (df_raw.pipe(clean_colnames).pipe(replace_missing_tokens))

    # ---- Rename mapping (edit if your column names differ) ----
    rename_map = {
        # IDs
        "Station": "Station",

        # Geo
        "Latitude": "Latitude",
        "Lat": "Latitude",
        "Longitude": "Longitude",
        "Lon": "Longitude",
        "Long": "Longitude",
        "Elevation": "Elevation_m",
        "Elevation_m": "Elevation_m",
        "Elev": "Elevation_m",

        # Weather
        "Total_Rainfall_mm": "Total_Rainfall_mm",
        "Total_Rainfall": "Total_Rainfall_mm",
        "Rainfall": "Total_Rainfall_mm",

        "Avg_Max_Temp_C": "Avg_Max_Temp_C",
        "Average_Max_Temperature": "Avg_Max_Temp_C",
        "Avg_Min_Temp_C": "Avg_Min_Temp_C",
        "Average_Min_Temperature": "Avg_Min_Temp_C",

        "Days_Temp_Above_30C": "Days_Temp_Above_30C",
        "DaysAbove30C": "Days_Temp_Above_30C",

        # Time
        "Month": "Month",
        "Year": "Year",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    df = standardize_station(df)

    # Coerce numeric columns
    num_cols = [
        "Latitude", "Longitude", "Elevation_m",
        "Total_Rainfall_mm", "Avg_Max_Temp_C", "Avg_Min_Temp_C",
        "Days_Temp_Above_30C", "Year"
    ]
    df = coerce_numeric(df, num_cols)
    if "Year" in df.columns:
        df["Year"] = df["Year"].astype("Int64")

    # Month/date
    if "Month" not in df.columns or "Year" not in df.columns:
        raise ValueError(
            "Missing 'Month' and/or 'Year' columns after rename. "
            "Edit rename_map in data_prep.py to match your Excel column names."
        )

    df["Month_num"] = df["Month"].apply(month_to_number).astype("Int64")
    df["report_month"] = pd.to_datetime(
        df["Year"].astype(str) + "-" + df["Month_num"].astype(str) + "-01",
        errors="coerce"
    )

    # Keep valid rows
    df_feat = df.dropna(subset=["Station", "report_month", "Latitude", "Longitude"]).copy()

    # Elevation band
    bins = [-1, 500, 1500, 3000, 9000]
    labels = ["Lowland", "Mid-hill", "High-hill", "Mountain"]
    if "Elevation_m" in df_feat.columns:
        df_feat["elev_band"] = pd.cut(df_feat["Elevation_m"], bins=bins, labels=labels)
    else:
        df_feat["elev_band"] = np.nan

    # DTR
    if "Avg_Max_Temp_C" in df_feat.columns and "Avg_Min_Temp_C" in df_feat.columns:
        df_feat["DTR_C"] = df_feat["Avg_Max_Temp_C"] - df_feat["Avg_Min_Temp_C"]
    else:
        df_feat["DTR_C"] = np.nan

    # Station-month climatology baseline (mean over available years)
    if "Total_Rainfall_mm" not in df_feat.columns:
        raise ValueError("Missing Total_Rainfall_mm. Update rename_map to map rainfall column correctly.")

    clim = (df_feat
            .groupby(["Station", "Month_num"], as_index=False)["Total_Rainfall_mm"]
            .mean()
            .rename(columns={"Total_Rainfall_mm": "station_month_clim_mm"}))
    df_feat = df_feat.merge(clim, on=["Station", "Month_num"], how="left")

    df_feat["rain_anom_pct"] = np.where(
        df_feat["station_month_clim_mm"] > 0,
        (df_feat["Total_Rainfall_mm"] / df_feat["station_month_clim_mm"] - 1) * 100,
        np.nan
    )

    # Risk index (rain anomaly + hot days), standardized by Month_num
    if "Days_Temp_Above_30C" not in df_feat.columns:
        df_feat["Days_Temp_Above_30C"] = np.nan

    df_feat["z_rain_anom"] = df_feat.groupby("Month_num")["rain_anom_pct"].transform(zscore)
    df_feat["z_hot_days"] = df_feat.groupby("Month_num")["Days_Temp_Above_30C"].transform(zscore)

    df_feat["risk_index"] = 0.6 * df_feat["z_rain_anom"].fillna(0) + 0.4 * df_feat["z_hot_days"].fillna(0)

    keep_cols = [
        "Station", "Latitude", "Longitude", "Elevation_m",
        "Total_Rainfall_mm", "Avg_Max_Temp_C", "Avg_Min_Temp_C",
        "Days_Temp_Above_30C", "DTR_C",
        "station_month_clim_mm", "rain_anom_pct",
        "z_rain_anom", "z_hot_days", "risk_index",
        "Month", "Year", "Month_num", "report_month",
        "elev_band", "sheet_name"
    ]
    df_feat = df_feat[[c for c in keep_cols if c in df_feat.columns]].copy()

    return df_feat


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df_master = build_master_from_excel(DATA_PATH)
    df_master.to_csv(OUT_CSV, index=False)

    print("Saved:", OUT_CSV)
    print("Shape:", df_master.shape)
    print("Columns:", list(df_master.columns))
    print(df_master.head())


if __name__ == "__main__":
    main()
