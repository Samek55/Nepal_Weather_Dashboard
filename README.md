# Nepal Weather Intelligence Dashboard

A Streamlit dashboard for exploring Nepal weather station data, including rainfall,
temperature, elevation bands, risk indicators, station rankings, and geospatial views.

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
