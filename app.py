import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import textwrap

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Nepal Weather Intelligence",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================
# GLOBAL STYLING
# =========================
GLOBAL_STYLE_HTML = textwrap.dedent(
    """
    <link href="https://fonts.googleapis.com/icon?family=Material+Icons" rel="stylesheet">
    <style>
      /* ===== TYPOGRAPHY & GLOBAL ===== */
      body,
      .stApp {
        font-family: 'Segoe UI', 'Roboto', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      }
      
      /* Ensure Material Icons font loads */
      .material-icons {
        font-family: 'Material Icons' !important;
        font-weight: normal;
        font-style: normal;
        font-size: 24px;
        display: inline-block;
        line-height: 1;
        text-transform: none;
        letter-spacing: normal;
        word-wrap: normal;
        white-space: nowrap;
        direction: ltr;
      }
      
      /* Show the Streamlit app menu */
      #MainMenu {visibility: visible !important;}
      footer {visibility: hidden;}
      
      /* ===== MAIN LAYOUT ===== */
      body { 
        background-color: #ffffff;
      }
      
      .block-container {
        padding-top: 1rem;
        padding-bottom: 1.25rem;
        padding-left: 1rem;
        padding-right: 1rem;
        max-width: 100% !important;
        background-color: #ffffff;
      }
      
      div[data-testid="stVerticalBlock"] { 
        gap: 0.55rem; 
      }
      
      /* ===== SIDEBAR STYLING ===== */
      [data-testid="stSidebar"] {
        background-color: #f8f9fa;
        border-right: 1px solid #e9ecef;
      }
      
      [data-testid="stSidebar"] * { 
        color: #2c3e50 !important; 
      }
      
      [data-testid="stSidebar"] .stSelectbox label,
      [data-testid="stSidebar"] .stMultiSelect label,
      [data-testid="stSidebar"] h2,
      [data-testid="stSidebar"] h3 { 
        color: #1a252f !important; 
        font-weight: 700;
        letter-spacing: 0.01em;
      }

      /* Sidebar markdown headings are overly spaced by global h2/h3 margins */
      [data-testid="stSidebar"] h2 {
        margin-top: 0.25rem !important;
        margin-bottom: 0.4rem !important;
      }
      [data-testid="stSidebar"] h3 {
        margin-top: 0.6rem !important;
        margin-bottom: 0.35rem !important;
      }
      
      [data-testid="stSidebar"] hr {
        border-color: #dee2e6;
        margin: 0.45rem 0;
      }
      
      /* ===== KPI METRIC CARDS ===== */
      div[data-testid="metric-container"],
      div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dfe6ef;
        border-radius: 12px;
        padding: 1.25rem !important;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06);
        min-height: 132px;
        transition: box-shadow 0.2s ease, transform 0.2s ease;
      }
      
      div[data-testid="metric-container"]:hover,
      div[data-testid="stMetric"]:hover {
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.1);
        transform: translateY(-1px);
      }
      
      div[data-testid="metric-container"] [data-testid="stMetricValue"],
      div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: 700;
        color: #1a252f !important;
        line-height: 1.2;
      }
      
      div[data-testid="metric-container"] [data-testid="stMetricLabel"],
      div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
        font-size: 0.8rem !important;
        color: #6c757d !important;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.5rem;
      }
      
      div[data-testid="metric-container"] [data-testid="stMetricDelta"],
      div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        font-size: 0.85rem !important;
        font-weight: 500;
      }
      
      /* ===== SECTION HEADERS ===== */
      .section-header {
        background: transparent;
        color: #1a252f !important;
        padding: 0.25rem 0;
        border-radius: 0;
        font-size: 1rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin-top: 1rem;
        margin-bottom: 0.75rem;
        box-shadow: none;
      }
      
      /* ===== TAB STYLING ===== */
      button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        color: #6c757d !important;
      }
      
      button[data-baseweb="tab"][aria-selected="true"] {
        color: #2c5aa0 !important;
        border-bottom-color: #2c5aa0 !important;
      }
      
      /* ===== APP BANNER / TITLE ===== */
      .app-banner {
        background: transparent;
        border: none;
        border-radius: 0;
        padding: 0.15rem 0 0.5rem 0;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        flex-wrap: wrap;
        box-shadow: none;
      }
      
      .app-banner h1 { 
        color: #1a252f !important; 
        margin: 0; 
        font-size: 2.25rem;
        font-weight: 800;
        letter-spacing: -0.01em;
      }
      
      .app-banner p  { 
        color: #6c757d !important; 
        margin: 0.3rem 0 0 0; 
        font-size: 0.95rem; 
        font-weight: 400;
      }
      
      .badge-group {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        justify-content: flex-end;
        align-items: center;
      }

      .badge {
        background: #eef2f7;
        border: 1px solid #d7dee8;
        border-radius: 999px;
        padding: 0.3rem 0.65rem;
        font-size: 0.72rem;
        color: #314155 !important;
        margin-left: 0;
        font-weight: 600;
        letter-spacing: 0.01em;
        white-space: nowrap;
      }

      .insight-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 0.25rem 0 0.75rem 0;
      }

      .insight-card {
        border: 1px solid #dfe6ef;
        border-radius: 8px;
        background: #ffffff;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
      }

      .insight-card strong {
        display: block;
        color: #1a252f;
        font-size: 0.8rem;
        letter-spacing: 0.04em;
        margin-bottom: 0.35rem;
        text-transform: uppercase;
      }

      .insight-card span {
        color: #2c3e50;
        font-size: 0.95rem;
        line-height: 1.45;
      }

      @media (max-width: 900px) {
        .insight-grid {
          grid-template-columns: 1fr;
        }
      }
      
      /* ===== CHART CONTAINERS ===== */
      [data-testid="stPlotlyChart"] {
        background: #ffffff;
        border: 1px solid #eeeeee;
        border-radius: 12px;
        padding: 0.2rem;
        overflow: hidden !important;
        width: 100% !important;
        box-sizing: border-box;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
      }

      [data-testid="stPlotlyChart"] > div {
        overflow: hidden !important;
        width: 100% !important;
      }

      [data-testid="stPlotlyChart"] .js-plotly-plot,
      [data-testid="stPlotlyChart"] .plot-container,
      [data-testid="stPlotlyChart"] .svg-container {
        width: 100% !important;
        max-width: 100% !important;
      }
      
      /* ===== EXPANDER STYLING ===== */
      .streamlit-expanderHeader {
        background-color: #f8f9fa;
        border: 1px solid #eeeeee;
        border-radius: 8px;
        font-weight: 600;
        color: #1a252f !important;
      }
      
      /* ===== BUTTON STYLING ===== */
      button[kind="primary"] {
        background-color: #2c5aa0 !important;
        color: white !important;
        border-radius: 8px;
        border: none;
        font-weight: 600;
      }
      
      /* ===== INPUT STYLING ===== */
      .stTextInput > div > div > input,
      .stNumberInput > div > div > input,
      .stSelectbox > div > div > select {
        border: 1px solid #eeeeee !important;
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
        background-color: #ffffff;
      }
      
      /* ===== DATAFRAME STYLING ===== */
      .dataframe {
        border-collapse: collapse;
        border: 1px solid #eeeeee;
        border-radius: 8px;
        overflow: hidden;
      }
      
      .dataframe thead {
        background-color: #f8f9fa;
        border-bottom: 1px solid #eeeeee;
      }
      
      .dataframe th {
        color: #1a252f;
        font-weight: 700;
        padding: 1rem;
        text-align: left;
      }
      
      .dataframe td {
        padding: 0.75rem 1rem;
        border-bottom: 1px solid #f0f0f0;
      }
      
      .dataframe tbody tr:hover {
        background-color: #f8f9fa;
      }
      
      /* ===== HEADING OVERRIDES ===== */
      h1, h2, h3, h4, h5, h6 {
        color: #1a252f !important;
        font-weight: 700;
        letter-spacing: -0.01em;
      }
      
      h1 { font-size: 2rem; margin-bottom: 0.5rem; }
      h2 { font-size: 1.5rem; margin-top: 1.5rem; margin-bottom: 0.75rem; }
      h3 { font-size: 1.25rem; margin-top: 1rem; margin-bottom: 0.5rem; }
      
      /* ===== TEXT STYLING ===== */
      p, span {
        color: #2c3e50;
        line-height: 1.6;
      }
      
      /* ===== DIVIDER ===== */
      hr {
        border: none;
        border-top: 1px solid #eeeeee;
        margin: 0.75rem 0;
      }
      
      /* ===== CAPTION / SMALL TEXT ===== */
      .caption {
        color: #6c757d !important;
        font-size: 0.85rem;
      }
      
      /* ===== MULTISELECT TAG STYLING (Filter Buttons) ===== */
      [data-testid="stMultiSelect"] .st-bw {
        background-color: #e8f0f8 !important;
        color: #2c5aa0 !important;
        border: 1px solid #b8d4f1 !important;
        border-radius: 6px;
      }
      
      div[data-baseweb="tag"] {
        background-color: #e8f0f8 !important;
        color: #2c5aa0 !important;
        border: 1px solid #b8d4f1 !important;
      }
      
      /* ===== ICON SAFETY ===== */
      /* Keep native Streamlit icon font mappings untouched. */
      svg {
        display: inline-block;
      }
    </style>
    """
)

if hasattr(st, "html"):
    st.html(GLOBAL_STYLE_HTML)
else:
    st.markdown(GLOBAL_STYLE_HTML, unsafe_allow_html=True)

# =========================
# CONFIG
# =========================
DATA_CSV = "data/master_station_month_clean.csv"
NEPAL_CENTER = {"lat": 28.2, "lon": 84.0}
NEPAL_ZOOM = 5.2
USE_NEW_MAP = hasattr(go, "Scattermap")

H_MAP   = 520
H_CHART = 470
H_TALL  = 560
H_HEATMAP = 620

METRIC_OPTIONS = {
    "⚠️ Risk Index":          "risk_index",
    "🌧️ Total Rainfall (mm)": "Total_Rainfall_mm",
    "📉 Rain Anomaly (%)":     "rain_anom_pct",
    "🌡️ Avg Max Temp (°C)":   "Avg_Max_Temp_C",
    "❄️ Avg Min Temp (°C)":   "Avg_Min_Temp_C",
    "🔥 Hot Days (>30°C)":    "Days_Temp_Above_30C",
    "↕️ DTR (°C)":            "DTR_C",
}

MONTH_ORDER = ["January","February","March","April","May","June",
               "July","August","September","October","November","December"]

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["report_month"] = pd.to_datetime(df.get("report_month"), errors="coerce")
    df["Latitude"]  = pd.to_numeric(df.get("Latitude"),  errors="coerce")
    df["Longitude"] = pd.to_numeric(df.get("Longitude"), errors="coerce")
    df = df.dropna(subset=["Station", "report_month"]).copy()
    df["month_str"] = df["report_month"].dt.strftime("%Y-%m")
    df["Year"]      = df["Year"].astype("Int64")
    if "DTR_C" not in df.columns and {"Avg_Max_Temp_C","Avg_Min_Temp_C"}.issubset(df.columns):
        df["DTR_C"] = (
            pd.to_numeric(df["Avg_Max_Temp_C"], errors="coerce")
            - pd.to_numeric(df["Avg_Min_Temp_C"], errors="coerce")
        )
    return df

df = load_data(DATA_CSV)

if "selected_station" not in st.session_state:
    top_risk = df.dropna(subset=["risk_index"]).sort_values("risk_index", ascending=False)
    st.session_state.selected_station = top_risk["Station"].iloc[0] if len(top_risk) else df["Station"].dropna().iloc[0]

# =========================
# SIDEBAR FILTERS
# =========================
with st.sidebar:
    st.markdown("## 🌦️ Nepal Weather\n**Intelligence Platform**")
    st.markdown("---")
    st.markdown("### 🔍 Filters")

    all_years = sorted(df["Year"].dropna().unique().tolist())
    year_sel = st.multiselect("📅 Year(s)", all_years, default=all_years)

    all_months = [m for m in MONTH_ORDER if m in df["Month"].dropna().unique()]
    month_sel = st.multiselect("🗓️ Month(s)", all_months, default=all_months)

    all_bands = sorted(df["elev_band"].dropna().unique())
    band_sel = st.multiselect("🏔️ Elevation Band(s)", all_bands, default=all_bands)

    all_stations = sorted(df["Station"].dropna().unique())
    station_search = st.multiselect("📍 Station(s) — optional", all_stations, default=[])

    st.markdown("---")
    st.markdown("### 🗺️ Map Options")
    metric_label  = st.selectbox("Map Metric", list(METRIC_OPTIONS.keys()), index=0)
    metric_col    = METRIC_OPTIONS[metric_label]
    show_density  = st.checkbox("Show density layer", value=True)

    st.markdown("---")
    st.markdown("### 📊 EDA Options")
    color_parallel = st.selectbox(
        "Parallel coords color",
        ["risk_index","Total_Rainfall_mm","rain_anom_pct","Avg_Max_Temp_C","Days_Temp_Above_30C"],
        index=0,
    )

    rain_range = None
    temp_range = None
    risk_range = None
    with st.expander("⚙️ Advanced Filters", expanded=False):
        if "Total_Rainfall_mm" in df.columns:
            rmin = float(df["Total_Rainfall_mm"].min(skipna=True))
            rmax = float(df["Total_Rainfall_mm"].max(skipna=True))
            rain_range = st.slider("Rainfall range (mm)", rmin, rmax, (rmin, rmax), step=10.0)
        if "Avg_Max_Temp_C" in df.columns:
            tmin = float(df["Avg_Max_Temp_C"].min(skipna=True))
            tmax = float(df["Avg_Max_Temp_C"].max(skipna=True))
            temp_range = st.slider("Max Temp range (°C)", tmin, tmax, (tmin, tmax), step=0.5)
        if "risk_index" in df.columns:
            q = pd.to_numeric(df["risk_index"], errors="coerce")
            qmin = float(q.min(skipna=True))
            qmax = float(q.max(skipna=True))
            risk_range = st.slider("Risk index range", qmin, qmax, (qmin, qmax), step=0.1)

    st.markdown("---")
    st.caption("Data: Nepal Weather Stations\nPowered by Streamlit & Plotly")


# =========================
# FILTER LOGIC
# =========================
def apply_filters(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    if year_sel:
        d = d[d["Year"].isin(year_sel)]
    if month_sel:
        d = d[d["Month"].isin(month_sel)]
    if band_sel:
        d = d[d["elev_band"].isin(band_sel)]
    if station_search:
        d = d[d["Station"].isin(station_search)]
    if rain_range and "Total_Rainfall_mm" in d.columns:
        d = d[pd.to_numeric(d["Total_Rainfall_mm"], errors="coerce").between(*rain_range)]
    if temp_range and "Avg_Max_Temp_C" in d.columns:
        d = d[pd.to_numeric(d["Avg_Max_Temp_C"], errors="coerce").between(*temp_range)]
    if risk_range and "risk_index" in d.columns:
        d = d[pd.to_numeric(d["risk_index"], errors="coerce").between(*risk_range)]
    return d.copy()

d = apply_filters(df)


# =========================
# KPI HELPER
# =========================
def make_kpis(data):
    rain = pd.to_numeric(data.get("Total_Rainfall_mm"), errors="coerce")
    risk = pd.to_numeric(data.get("risk_index"),        errors="coerce")
    hotd = pd.to_numeric(data.get("Days_Temp_Above_30C"), errors="coerce")
    temp = pd.to_numeric(data.get("Avg_Max_Temp_C"),    errors="coerce")
    return {
        "stations":     int(data["Station"].nunique())  if len(data) else 0,
        "records":      len(data),
        "avg_rain":     float(rain.mean()) if rain.notna().any() else np.nan,
        "max_rain":     float(rain.max())  if rain.notna().any() else np.nan,
        "avg_hot_days": float(hotd.mean()) if hotd.notna().any() else np.nan,
        "avg_risk":     float(risk.mean()) if risk.notna().any() else np.nan,
        "avg_temp":     float(temp.mean()) if temp.notna().any() else np.nan,
    }


def make_previous_year_deltas(data: pd.DataFrame, current_kpis: dict) -> dict:
    if "Year" not in data.columns or not year_sel:
        return {}

    numeric_years = [int(y) for y in year_sel if not pd.isna(y)]
    if not numeric_years:
        return {}

    previous_year = min(numeric_years) - 1
    prev_data = data[data["Year"] == previous_year]
    if prev_data.empty:
        return {}

    prev_kpis = make_kpis(prev_data)
    specs = {
        "avg_rain": ("mm", 1),
        "avg_temp": ("°C", 1),
        "avg_hot_days": ("", 1),
        "avg_risk": ("", 2),
    }
    deltas = {}
    for key, (suffix, decimals) in specs.items():
        current = current_kpis.get(key)
        previous = prev_kpis.get(key)
        if pd.notna(current) and pd.notna(previous):
            delta = current - previous
            deltas[key] = f"{delta:+.{decimals}f}{suffix}"
    return deltas


def fmt(val, dec=1, suffix=""):
    return f"{val:.{dec}f}{suffix}" if not (isinstance(val, float) and np.isnan(val)) else "—"


def numeric_col(data: pd.DataFrame, col: str) -> pd.Series:
    if col not in data.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(data[col], errors="coerce")


def risk_tier(value) -> str:
    if pd.isna(value):
        return "Unknown"
    if value >= 1.25:
        return "Critical"
    if value >= 0.5:
        return "Elevated"
    if value <= -0.5:
        return "Below Normal"
    return "Normal"


def make_insights(data: pd.DataFrame) -> list[tuple[str, str]]:
    if data.empty:
        return [("Filtered View", "No records match the current filters.")]

    risk = numeric_col(data, "risk_index")
    rain = numeric_col(data, "Total_Rainfall_mm")
    temp = numeric_col(data, "Avg_Max_Temp_C")

    insights = []
    if risk.notna().any():
        high = data.loc[risk.idxmax()]
        insights.append((
            "Highest Risk Station",
            f"{high['Station']} is leading the filtered view with risk index {risk.max():.2f}.",
        ))
        critical_share = (risk >= 1.25).mean() * 100
        insights.append((
            "Critical Exposure",
            f"{critical_share:.1f}% of matching station-month records are in the critical risk tier.",
        ))

    if rain.notna().any() and temp.notna().any():
        wettest_month = (
            data.assign(_rain=rain)
            .dropna(subset=["_rain"])
            .groupby("Month", observed=False)["_rain"]
            .mean()
            .sort_values(ascending=False)
            .head(1)
        )
        hottest_month = (
            data.assign(_temp=temp)
            .dropna(subset=["_temp"])
            .groupby("Month", observed=False)["_temp"]
            .mean()
            .sort_values(ascending=False)
            .head(1)
        )
        if len(wettest_month) and len(hottest_month):
            insights.append((
                "Season Signal",
                f"{wettest_month.index[0]} is wettest on average, while {hottest_month.index[0]} is hottest.",
            ))

    return insights[:3]


def make_rank_table(data: pd.DataFrame, col: str) -> pd.DataFrame:
    if data.empty:
        return pd.DataFrame()
    col = col if col in data.columns else "risk_index"
    out = (
        data.assign(
            risk_tier=lambda x: numeric_col(x, "risk_index").apply(risk_tier),
            metric_value=lambda x: numeric_col(x, col),
        )
        .sort_values("metric_value", ascending=False)
        .loc[:, [c for c in [
            "Station", "Month", "Year", "elev_band", "metric_value", "risk_tier",
            "Total_Rainfall_mm", "rain_anom_pct", "Avg_Max_Temp_C", "Days_Temp_Above_30C"
        ] if c in data.columns or c in ["metric_value", "risk_tier"]]]
        .head(25)
    )
    return out.rename(columns={"metric_value": col})


def make_monthly_risk_heatmap(data: pd.DataFrame, height=H_CHART):
    if data.empty or "risk_index" not in data.columns:
        return go.Figure().update_layout(title="Monthly Risk Heatmap (no data)", height=height)
    heat = (
        data.dropna(subset=["Year", "Month"])
        .assign(risk_index=numeric_col(data, "risk_index"))
        .pivot_table(index="Year", columns="Month", values="risk_index", aggfunc="mean", observed=False)
        .reindex(columns=MONTH_ORDER)
    )
    fig = px.imshow(
        heat,
        aspect="auto",
        color_continuous_scale="RdYlBu_r",
        title="Monthly Risk Heatmap",
        labels={"color": "Avg Risk", "x": "Month", "y": "Year"},
    )
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=height)
    return fig


def make_cluster_scatter(data: pd.DataFrame, height=H_CHART):
    features = ["Total_Rainfall_mm", "Avg_Max_Temp_C", "Days_Temp_Above_30C", "risk_index"]
    station = make_station_agg(data)
    cols = [c for c in features if c in station.columns]
    clean = station.dropna(subset=cols).copy()
    if len(clean) < 4 or len(cols) < 3:
        return go.Figure().update_layout(title="Station Climate Clusters (insufficient data)", height=height)

    x = StandardScaler().fit_transform(clean[cols])
    n_clusters = min(4, len(clean))
    clean["cluster"] = KMeans(n_clusters=n_clusters, n_init=10, random_state=42).fit_predict(x).astype(str)
    if "risk_index" in clean.columns:
        risk = pd.to_numeric(clean["risk_index"], errors="coerce").fillna(0)
        clean["_risk_size"] = np.clip(risk - risk.min() + 0.1, 0.1, None)
    fig = px.scatter(
        clean,
        x="Avg_Max_Temp_C",
        y="Total_Rainfall_mm",
        color="cluster",
        size="_risk_size" if "_risk_size" in clean.columns else None,
        hover_name="Station",
        hover_data=[c for c in ["elev_band", "Days_Temp_Above_30C", "DTR_C"] if c in clean.columns],
        title="Station Climate Clusters",
        labels={"cluster": "Cluster", "Avg_Max_Temp_C": "Avg Max Temp (°C)", "Total_Rainfall_mm": "Rainfall (mm)"},
        template="plotly_white",
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=height,
                      legend=dict(orientation="h", y=-0.15))
    return fig


def filtered_csv(data: pd.DataFrame) -> bytes:
    return data.to_csv(index=False).encode("utf-8")


# =========================
# CHART HELPERS
# =========================
def _map_layout(fig, height):
    fig.update_layout(
        template="plotly_white", height=height,
        margin=dict(l=5, r=5, t=38, b=5),
        clickmode="event+select", uirevision="keep",
    )
    cfg = dict(style="open-street-map",
               center=dict(lat=NEPAL_CENTER["lat"], lon=NEPAL_CENTER["lon"]),
               zoom=NEPAL_ZOOM)
    if USE_NEW_MAP:
        fig.update_layout(map=cfg)
    else:
        fig.update_layout(mapbox=dict(**cfg))
    return fig


def make_map(data, col, density=True, height=H_MAP):
    fig = go.Figure()
    d2  = data.dropna(subset=["Latitude","Longitude"]).copy()
    if len(d2) == 0:
        fig.update_layout(title="No valid lat/lon data")
        return _map_layout(fig, height)

    col = col if col in d2.columns else "Total_Rainfall_mm"
    z   = pd.to_numeric(d2[col], errors="coerce").replace([np.inf,-np.inf], np.nan)
    rain = pd.to_numeric(d2.get("Total_Rainfall_mm"), errors="coerce").fillna(0)

    if density:
        dc_args = dict(lat=d2["Latitude"], lon=d2["Longitude"], z=z.fillna(0),
                       radius=18, opacity=0.45, colorscale="Viridis",
                       name="Density", hoverinfo="skip")
        if USE_NEW_MAP and hasattr(go, "Densitymap"):
            fig.add_trace(go.Densitymap(**dc_args))
        else:
            fig.add_trace(go.Densitymapbox(**dc_args))

    clip   = np.nanpercentile(rain, 95) if rain.notna().any() else 10
    msz    = np.clip(rain, 0, clip)
    sizeref = (2.0 * msz.max() / (28**2)) if msz.max() > 0 else 1

    customdata = np.stack([
        d2["Station"].astype(str).values,
        pd.to_numeric(d2.get("Elevation_m"),         errors="coerce").fillna(0).values,
        pd.to_numeric(d2.get("Total_Rainfall_mm"),   errors="coerce").fillna(np.nan).values,
        pd.to_numeric(d2.get("rain_anom_pct"),       errors="coerce").fillna(np.nan).values,
        pd.to_numeric(d2.get("Avg_Max_Temp_C"),      errors="coerce").fillna(np.nan).values,
        pd.to_numeric(d2.get("Days_Temp_Above_30C"), errors="coerce").fillna(np.nan).values,
        pd.to_numeric(d2.get("risk_index"),          errors="coerce").fillna(np.nan).values,
        d2.get("elev_band", pd.Series(["—"]*len(d2))).astype(str).values,
    ], axis=1)

    marker_kw = dict(size=msz, sizemode="area", sizeref=sizeref,
                     color=z, colorscale="Viridis", showscale=True,
                     colorbar=dict(title=col, thickness=12), opacity=0.9)
    ht = ("<b>%{customdata[0]}</b><br>"
          "Band: %{customdata[7]}<br>"
          "Elevation: %{customdata[1]:.0f} m<br>"
          "Rain: %{customdata[2]:.1f} mm<br>"
          "Anomaly: %{customdata[3]:.1f}%<br>"
          "Max Temp: %{customdata[4]:.1f} °C<br>"
          "Hot Days: %{customdata[5]:.0f}<br>"
          "Risk: %{customdata[6]:.2f}<extra></extra>")

    sc_args = dict(lat=d2["Latitude"], lon=d2["Longitude"], mode="markers",
                   marker=marker_kw, customdata=customdata, hovertemplate=ht, name="Stations")
    if USE_NEW_MAP:
        fig.add_trace(go.Scattermap(**sc_args))
    else:
        fig.add_trace(go.Scattermapbox(**sc_args))

    fig.update_layout(title=f"Nepal Stations — {col}")
    return _map_layout(fig, height)


def make_top15_bar(data, col, height=H_CHART):
    col = col if col in data.columns else "risk_index"
    top = (data.dropna(subset=[col])
               .sort_values(col, ascending=False)
               .head(15)
               .sort_values(col, ascending=True)
               .copy())
    fig = px.bar(
        top, x=col, y="Station", orientation="h",
        color="elev_band" if "elev_band" in top.columns else None,
        custom_data=["Station"],
        hover_data=[c for c in ["Total_Rainfall_mm","rain_anom_pct","Avg_Max_Temp_C",
                                 "Days_Temp_Above_30C","Elevation_m","risk_index"] if c in top.columns],
        title=f"Top 15 Stations — {col}",
        color_discrete_sequence=px.colors.qualitative.Dark24,
        template="plotly_white",
    )
    fig.update_layout(height=height, margin=dict(l=5, r=5, t=38, b=5),
                      clickmode="event+select",
                      legend=dict(orientation="h", y=-0.15))
    return fig


def make_timeseries(data_full, station, height=H_TALL):
    ts = data_full[data_full["Station"] == station].sort_values("report_month").copy()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=ts["report_month"],
               y=pd.to_numeric(ts.get("Total_Rainfall_mm"), errors="coerce"),
               name="Rain (mm)", marker_color="#5c85e6", opacity=0.8),
        secondary_y=False)
    fig.add_trace(
        go.Scatter(x=ts["report_month"],
                   y=pd.to_numeric(ts.get("Avg_Max_Temp_C"), errors="coerce"),
                   mode="lines+markers", name="Max Temp (°C)",
                   line=dict(color="#e74c3c", width=2)),
        secondary_y=True)
    if "risk_index" in ts.columns:
        fig.add_trace(
            go.Scatter(x=ts["report_month"],
                       y=pd.to_numeric(ts.get("risk_index"), errors="coerce"),
                       mode="lines", name="Risk Index",
                       line=dict(color="#f39c12", width=2, dash="dot")),
            secondary_y=True)
    fig.update_layout(
        template="plotly_white", height=height,
        title=f"Station Deep-Dive: {station}",
        margin=dict(l=5, r=5, t=38, b=5),
        legend=dict(orientation="h", y=-0.12),
    )
    fig.update_yaxes(title_text="Rain (mm)", secondary_y=False)
    fig.update_yaxes(title_text="Temp (°C) / Risk", secondary_y=True)
    return fig


def make_station_agg(data):
    num_cols = ["Total_Rainfall_mm","rain_anom_pct","Avg_Max_Temp_C",
                "Avg_Min_Temp_C","DTR_C","Days_Temp_Above_30C","risk_index"]
    existing = [c for c in num_cols if c in data.columns]
    agg = data.groupby("Station", as_index=False)[existing].mean(numeric_only=True)
    if "elev_band" in data.columns:
        bm = data[["Station","elev_band"]].dropna().drop_duplicates("Station")
        agg = agg.merge(bm, on="Station", how="left")
    return agg


def make_parallel_coords(data_agg, color_col="risk_index", height=H_CHART):
    cols = [c for c in ["Total_Rainfall_mm","Avg_Max_Temp_C","Avg_Min_Temp_C",
                         "DTR_C","Days_Temp_Above_30C","risk_index"] if c in data_agg.columns]
    if len(cols) < 3 or len(data_agg) == 0:
        fig = go.Figure()
        fig.update_layout(title="Parallel Coordinates (insufficient data)", height=height)
        return fig
    dpc = data_agg[cols].copy()
    for c in cols:
        dpc[c] = pd.to_numeric(dpc[c], errors="coerce").fillna(dpc[c].median(skipna=True))
    cc = color_col if color_col in dpc.columns else cols[-1]
    fig = px.parallel_coordinates(
        dpc, dimensions=cols, color=cc,
        color_continuous_scale=px.colors.sequential.Viridis,
        title="Parallel Coordinates — Station Averages",
    )
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=height)
    return fig


def make_corr_heatmap(data, height=H_CHART):
    cols = ["Total_Rainfall_mm","rain_anom_pct","Avg_Max_Temp_C","Avg_Min_Temp_C",
            "DTR_C","Days_Temp_Above_30C","risk_index"]
    cols = [c for c in cols if c in data.columns]
    corr = data[cols].apply(pd.to_numeric, errors="coerce").corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="Viridis",
                    zmin=-1, zmax=1, title="Correlation Heatmap")
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=height)
    return fig


def make_rainfall_dist(data, height=H_CHART):
    fig = px.histogram(
        data.dropna(subset=["Total_Rainfall_mm"]),
        x="Total_Rainfall_mm", nbins=35, marginal="box",
        color="elev_band" if "elev_band" in data.columns else None,
        title="Rainfall Distribution (mm)",
        labels={"Total_Rainfall_mm": "Total Rainfall (mm)"},
        color_discrete_sequence=px.colors.qualitative.Dark24,
        template="plotly_white",
    )
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=height,
                      legend=dict(orientation="h", y=-0.15))
    return fig


def make_temp_rain_scatter(data, height=H_CHART):
    d3 = data.dropna(subset=["Total_Rainfall_mm","Avg_Max_Temp_C"]).copy()
    # Plotly requires size >= 0; clip and shift risk_index so all values are positive
    if "risk_index" in d3.columns:
        risk = pd.to_numeric(d3["risk_index"], errors="coerce").fillna(0)
        d3["_bubble_size"] = np.clip(risk - risk.min() + 0.1, 0.1, None)
        size_col = "_bubble_size"
    else:
        size_col = None
    fig = px.scatter(
        d3, x="Avg_Max_Temp_C", y="Total_Rainfall_mm",
        color="elev_band" if "elev_band" in d3.columns else None,
        size=size_col,
        size_max=22,
        hover_name="Station",
        hover_data={c: True for c in ["risk_index","Days_Temp_Above_30C","elev_band"] if c in d3.columns},
        title="Max Temp vs Rainfall (bubble size = risk)",
        labels={"Avg_Max_Temp_C":"Avg Max Temp (°C)","Total_Rainfall_mm":"Total Rainfall (mm)"},
        color_discrete_sequence=px.colors.qualitative.Dark24,
        template="plotly_white",
    )
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=height,
                      legend=dict(orientation="h", y=-0.15))
    return fig


def make_temporal_trends(data, height=H_CHART):
    trend = (data.dropna(subset=["report_month"])
             .groupby("report_month", as_index=False)
             .agg(avg_rain=("Total_Rainfall_mm","mean"),
                  avg_max_temp=("Avg_Max_Temp_C","mean"),
                  avg_risk=("risk_index","mean")))
    fig = px.line(
        trend, x="report_month",
        y=["avg_rain","avg_max_temp","avg_risk"],
        title="Temporal Trends — Rain · Max Temp · Risk",
        labels={"value":"Value","report_month":"Month","variable":"Metric"},
        template="plotly_white",
        color_discrete_map={"avg_rain":"#5c85e6","avg_max_temp":"#e74c3c","avg_risk":"#f39c12"},
    )
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=height,
                      legend=dict(orientation="h", y=-0.15))
    return fig


def make_monthly_rain_box(data, height=H_CHART):
    d = data.dropna(subset=["Month","Total_Rainfall_mm"]).copy()
    d["Month"] = pd.Categorical(d["Month"], categories=MONTH_ORDER, ordered=True)
    d = d.sort_values("Month")
    fig = px.box(d, x="Month", y="Total_Rainfall_mm", points="outliers",
                 color="Month",
                 title="Monthly Rainfall Distribution",
                 labels={"Total_Rainfall_mm":"Total Rainfall (mm)"},
                 template="plotly_white",
                 color_discrete_sequence=px.colors.qualitative.Dark24)
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=height,
                      showlegend=False)
    return fig


def make_violin_hotdays(data, height=H_CHART):
    d4 = data.dropna(subset=["Days_Temp_Above_30C","elev_band"]).copy()
    if len(d4) == 0:
        return go.Figure().update_layout(title="No data", height=height)
    fig = px.violin(d4, x="elev_band", y="Days_Temp_Above_30C",
                    box=True, points="all", color="elev_band",
                    title="Hot Days (>30°C) by Elevation Band",
                    labels={"elev_band":"Elevation Band","Days_Temp_Above_30C":"Hot Days"},
                    color_discrete_sequence=px.colors.qualitative.Dark24,
                    template="plotly_white")
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=height, showlegend=False)
    return fig


def make_rain_by_elev(data, height=H_CHART):
    d2 = data.dropna(subset=["Total_Rainfall_mm","elev_band"]).copy()
    fig = px.box(d2, x="elev_band", y="Total_Rainfall_mm", points="all",
                 color="elev_band",
                 title="Rainfall (mm) by Elevation Band",
                 labels={"elev_band":"Elevation Band","Total_Rainfall_mm":"Total Rainfall (mm)"},
                 color_discrete_sequence=px.colors.qualitative.Set2,
                 template="plotly_white")
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=height, showlegend=False)
    return fig


# =========================
# APP HEADER
# =========================
st.markdown(
    """
    <div class="app-banner">
      <div>
        <h1>🌦️ Nepal Weather Intelligence</h1>
        <p>Resilient Climate Insights · Weather Risk KPIs · Rapid Decision Support</p>
      </div>
      <div class="badge-group">
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================
# KPI ROW
# =========================
k = make_kpis(d)
prev_delta = make_previous_year_deltas(df, k)

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("📍 Stations",       fmt(k["stations"], 0))
c2.metric("📊 Records",        f"{k['records']:,}")
c3.metric("🌧️ Avg Rain (mm)",  fmt(k["avg_rain"]), delta=prev_delta.get("avg_rain"))
c4.metric("🌡️ Avg Max Temp",   fmt(k["avg_temp"]) + " °C", delta=prev_delta.get("avg_temp"))
c5.metric("🔥 Avg Hot Days",   fmt(k["avg_hot_days"]), delta=prev_delta.get("avg_hot_days"))
c6.metric("⚠️ Avg Risk Index",  fmt(k["avg_risk"], 2), delta=prev_delta.get("avg_risk"))

if d.empty:
    st.warning("No records match the current filters. Adjust the sidebar filters to restore the dashboard.")
    st.stop()

insights = make_insights(d)
insight_html = "".join(
    f"<div class='insight-card'><strong>{title}</strong><span>{body}</span></div>"
    for title, body in insights
)
st.markdown(f"<div class='insight-grid'>{insight_html}</div>", unsafe_allow_html=True)

tool_col1, tool_col2, tool_col3 = st.columns([1.1, 1.1, 1.4])
with tool_col1:
    st.download_button(
        "⬇️ Download filtered CSV",
        data=filtered_csv(d),
        file_name="nepal_weather_filtered.csv",
        mime="text/csv",
        use_container_width=True,
    )
with tool_col2:
    st.download_button(
        "⬇️ Download top-risk CSV",
        data=filtered_csv(make_rank_table(d, "risk_index")),
        file_name="nepal_weather_top_risk.csv",
        mime="text/csv",
        use_container_width=True,
    )
with tool_col3:
    st.caption(f"Current scope: {k['records']:,} records across {k['stations']:,} stations.")

st.markdown("---")

# ═══════════════════════════════════════════════════
# SECTION 1 — EDA: UNIVARIATE & TEMPORAL
# ═══════════════════════════════════════════════════
st.markdown('<div class="section-header", style="font-size: 24px;"><h4>Univariate &amp; Temporal Analysis</div>', unsafe_allow_html=True)
e1, e2 = st.columns(2)
with e1:
    st.plotly_chart(make_rainfall_dist(d, height=H_CHART), use_container_width=True, key="rain_dist")
with e2:
    st.plotly_chart(make_temporal_trends(d, height=H_CHART), use_container_width=True, key="temporal_trends")

st.markdown("---")

# ═══════════════════════════════════════════════════
# SECTION 2 — EDA: ELEVATION & TEMPERATURE
# ═══════════════════════════════════════════════════
st.markdown('<div class="section-header",style="font-size:24px;"><h4>Elevation &amp; Temperature Relationships</div>', unsafe_allow_html=True)
e3, e4 = st.columns(2)
with e3:
    st.plotly_chart(make_rain_by_elev(d, height=H_CHART), use_container_width=True, key="rain_by_elev")
with e4:
    st.plotly_chart(make_temp_rain_scatter(d, height=H_CHART), use_container_width=True, key="temp_rain_scatter_1")

st.markdown("---")

# ═══════════════════════════════════════════════════
# SECTION 3 — EDA: SEASONAL & HEAT EXTREMES
# ═══════════════════════════════════════════════════
st.markdown('<div class="section-header"><h4>Seasonal Patterns &amp; Heat Extremes</div>', unsafe_allow_html=True)
e5, e6 = st.columns(2)
with e5:
    st.plotly_chart(make_monthly_rain_box(d, height=H_CHART), use_container_width=True, key="monthly_rain_box")
with e6:
    st.plotly_chart(make_violin_hotdays(d, height=H_CHART), use_container_width=True, key="violin_hotdays")

st.markdown("---")

# ═══════════════════════════════════════════════════
# SECTION 4 — EDA: MULTIVARIATE & CORRELATIONS
# ═══════════════════════════════════════════════════
st.markdown('<div class="section-header"><h4>Multivariate &amp; Correlation Analysis</div>', unsafe_allow_html=True)
st.plotly_chart(make_corr_heatmap(d, height=H_HEATMAP), use_container_width=True, key="corr_heatmap")

st.markdown("---")

# ═══════════════════════════════════════════════════
# SECTION 5 — ADVANCED ANALYTICS
# ═══════════════════════════════════════════════════
st.markdown('<div class="section-header"><h4>Advanced Risk Intelligence</div>', unsafe_allow_html=True)
adv1, adv2 = st.columns(2)
with adv1:
    st.plotly_chart(make_monthly_risk_heatmap(d, height=H_CHART), use_container_width=True, key="monthly_risk_heatmap")
with adv2:
    st.plotly_chart(make_cluster_scatter(d, height=H_CHART), use_container_width=True, key="cluster_scatter")

rank_table = make_rank_table(d, metric_col)
if not rank_table.empty:
    st.dataframe(rank_table, use_container_width=True, hide_index=True)

st.markdown("---")

# ═══════════════════════════════════════════════════
# SECTION 6 — DASHBOARD: GEOSPATIAL & MULTIVARIATE
# ═══════════════════════════════════════════════════
st.markdown('<div class="section-header"><h4>Geospatial Risk Map &amp; Multivariate View</div>', unsafe_allow_html=True)
col_map, col_pc = st.columns([1.3, 1])

with col_map:
    map_fig = make_map(d, metric_col, density=show_density, height=H_MAP)
    map_event = st.plotly_chart(
        map_fig, use_container_width=True,
        config={"displayModeBar": False, "scrollZoom": True},
        on_select="rerun", selection_mode=["points"],
    )
    try:
        pts = map_event.selection.points if map_event and map_event.selection else []
        if pts:
            s = pts[0].get("customdata", [None])[0]
            if s: st.session_state.selected_station = str(s)
    except Exception:
        pass

with col_pc:
    d_agg = make_station_agg(d)
    pc_fig = make_parallel_coords(d_agg, color_col=color_parallel, height=H_MAP)
    st.plotly_chart(pc_fig, use_container_width=True)

st.markdown("---")

# ═══════════════════════════════════════════════════
# SECTION 7 — DASHBOARD: RANKING & STATION DEEP-DIVE
# ═══════════════════════════════════════════════════
st.markdown('<div class="section-header">🏆 Station Ranking &amp; Deep-Dive</div>', unsafe_allow_html=True)
col_bar, col_ts = st.columns([1, 1.2])

with col_bar:
    bar_fig = make_top15_bar(d, metric_col, height=H_TALL)
    bar_event = st.plotly_chart(
        bar_fig, use_container_width=True,
        config={"displayModeBar": False},
        on_select="rerun", selection_mode=["points"],
    )
    try:
        pts = bar_event.selection.points if bar_event and bar_event.selection else []
        if pts:
            s = pts[0].get("customdata", [None])[0] or pts[0].get("y")
            if s: st.session_state.selected_station = str(s)
    except Exception:
        pass

with col_ts:
    station_list = sorted(d["Station"].dropna().unique())
    if station_list:
        sel = st.selectbox(
            "🔎 Select / click station on map or bar chart",
            station_list,
            index=station_list.index(st.session_state.selected_station)
                  if st.session_state.selected_station in station_list else 0,
            key="dash_station_select",
        )
        st.session_state.selected_station = sel

        row = d[d["Station"] == sel].head(1)
        if len(row):
            r = row.iloc[0]
            def sv(field, dec=1, suf=""):
                v = pd.to_numeric(r.get(field), errors="coerce")
                return f"{v:.{dec}f}{suf}" if not (isinstance(v, float) and np.isnan(v)) else "—"
            st.markdown(
                f"""
                <div style='background:#f0f4ff;border-radius:8px;padding:0.6rem 1rem;
                            border-left:4px solid #3f5bd5;margin-bottom:0.5rem;font-size:0.85rem;'>
                <b style='font-size:1rem'>{sel}</b><br>
                🏔️ Band: <b>{r.get("elev_band","—")}</b> &nbsp;|&nbsp;
                📏 Elev: <b>{sv("Elevation_m",0)} m</b><br>
                🌧️ Rain: <b>{sv("Total_Rainfall_mm")} mm</b> &nbsp;|&nbsp;
                📉 Anomaly: <b>{sv("rain_anom_pct")}%</b><br>
                🌡️ Max Temp: <b>{sv("Avg_Max_Temp_C")} °C</b> &nbsp;|&nbsp;
                ❄️ Min Temp: <b>{sv("Avg_Min_Temp_C")} °C</b><br>
                🔥 Hot Days: <b>{sv("Days_Temp_Above_30C",0)}</b> &nbsp;|&nbsp;
                ⚠️ Risk Index: <b>{sv("risk_index",2)}</b>
                </div>
                """,
                unsafe_allow_html=True,
            )

        ts_fig = make_timeseries(df, sel, height=H_TALL - 80)
        st.plotly_chart(ts_fig, use_container_width=True)
    else:
        st.warning("No stations match the current filters.")

