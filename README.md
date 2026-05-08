# Nepal Weather Intelligence Dashboard

A Streamlit dashboard for exploring Nepal weather station data, including rainfall,
temperature, elevation bands, risk indicators, station rankings, and geospatial views.

## Highlights

- Interactive sidebar filters for year, month, elevation band, station, rainfall,
  temperature, and risk range.
- Executive insight cards that summarize the highest-risk station, critical exposure,
  and seasonal signals for the current filtered view.
- KPI cards with previous-year deltas when comparison data is available.
- Plotly geospatial station map with density layer and click-to-select station drilldown.
- Advanced analytics including monthly risk heatmap, climate clustering, correlation
  analysis, ranking tables, and station-level time series.
- CSV export for both the filtered dataset and the current top-risk records.

## Project Files

- `app.py` - Streamlit dashboard.
- `data_prep.py` - Excel-to-CSV preparation script.
- `Datasets.xlsx` - Source weather workbook.
- `data/master_station_month_clean.csv` - Prepared dashboard dataset.
- `requirements.txt` - Python dependencies.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run The Dashboard

```powershell
streamlit run app.py
```

## Rebuild The Prepared Data

By default, `data_prep.py` reads `Datasets.xlsx` from the project root and writes
`data/master_station_month_clean.csv`.

```powershell
python data_prep.py
```

To use a different workbook path:

```powershell
$env:NEPAL_WEATHER_DATASET = "C:\path\to\Datasets.xlsx"
python data_prep.py
```
