# Dengue Outbreak Forecasting API — 64 Districts (Server)

FastAPI backend serving precomputed 1-week-ahead dengue case forecasts for all 64 districts of Bangladesh using the **50/50 Blend model**:

```text
pred_blend = 0.5 * GBM-log(+transfer) + 0.5 * persistence
```

- **Held-out 2025 Performance:** Blend MAE `8.61` vs Mean-3yr baseline `31.98` (`73.1%` lower error, beats baseline in `63/64` districts).
- **Note on `model/lstm_transfer_model.pt`:** Included for research comparison/archival only. In held-out 2025 evaluation, LSTM (`MAE 11.31`) did not beat the Blend (`MAE 8.61`), so `torch` is intentionally omitted from `requirements.txt` and production inference uses the precomputed LightGBM + persistence Blend.

## How Forecasting Works

- **Precomputed Snapshot (`data/forecasts_latest.json`):** `jobs/weekly_forecast.py` scores all 43 features in `predict_blend.py` (`FEATS`) once per cycle, computes top-7 TreeSHAP feature contributions (`data/shap_values.csv`), and writes `data/forecasts_latest.json`. API endpoints read directly from this JSON and never run LightGBM per request.
- **Daily Auto-Refresh (`jobs/daily_refresh.py`):** Scheduled daily at **09:00 Asia/Dhaka** via `.github/workflows/daily_refresh.yml` (or locally / Render cron via `--once`):
  1. `scraper/dghs_daily.py` fetches the latest DGHS daily bulletin PDF (`https://old.dghs.gov.bd/images/docs/vpr/YYYYMMDD_dengue_all.pdf`, up to 3 days fallback), validates 64 districts and national total (`1..4999`), and updates `data/dengue_district_daily_observed.csv` + `data/last_updated.json`.
  2. `scraper/weather.py` fetches 30-day rainfall & temperature for all 64 districts from Open-Meteo into `data/weather_latest.csv`.
  3. `jobs/build_weekly_panel.py` + `jobs/weekly_forecast.py` rebuild the 43-feature weekly panel and refresh `data/forecasts_latest.json` & `data/shap_values.csv`.

## API Endpoints & Protection

- `GET /`, `GET /health`, `GET /summary`, `GET /districts`
- `GET /predict?district=Dhaka` (cached 1-hour TTL)
- `GET /shap?district=Dhaka` (top-7 TreeSHAP drivers from `data/shap_values.csv`)
- `GET /division/{name}`, `GET /top10` (cached 1-hour TTL)
- `GET /timeseries?district=Dhaka&split=test|2026|all`
- `GET /whatif?district=Dhaka&cases_last_week=...&rain_mm_3w_ago=...` (fast precomputed sensitivity simulation)
- **Rate Limiting & Logging:** 60 requests/minute per IP (`HTTP 429` when exceeded) + structured request logging.

## Run Locally

```bash
pip install -r requirements.txt
python test_api.py
uvicorn app:app --reload --port 8000
```

## Run with Docker

```bash
docker build -t dengue-server .
docker run -p 8000:8000 -e ALLOWED_ORIGINS="http://localhost:3000" dengue-server
```
