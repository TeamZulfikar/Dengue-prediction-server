"""
db.py — PostgreSQL (Supabase / Neon) storage layer for Dengue Outbreak Forecasting.
Reads DATABASE_URL from environment variables; never hardcodes secrets.

Tables:
  - district_daily(date, district, division, new_cases, new_deaths, cumulative_cases, cumulative_deaths, source_pdf)
  - weekly_forecast(week_start, district, division, lat, lon, actual_week, actual_cases, pred_blend, pred_gbm, pred_persist, risk_level, reasons_json)
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger("dengue-db")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS district_daily (
    date               DATE NOT NULL,
    district           TEXT NOT NULL,
    division           TEXT NOT NULL,
    new_cases          INTEGER,
    new_deaths         INTEGER,
    cumulative_cases   INTEGER,
    cumulative_deaths  INTEGER,
    source_pdf         TEXT,
    created_at         TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (date, district)
);

CREATE TABLE IF NOT EXISTS weekly_forecast (
    week_start    DATE NOT NULL,
    district      TEXT NOT NULL,
    division      TEXT NOT NULL,
    lat           DOUBLE PRECISION,
    lon           DOUBLE PRECISION,
    actual_week   DATE,
    actual_cases  DOUBLE PRECISION,
    pred_blend    DOUBLE PRECISION NOT NULL,
    pred_gbm      DOUBLE PRECISION NOT NULL,
    pred_persist  DOUBLE PRECISION NOT NULL,
    risk_level    TEXT NOT NULL,
    reasons_json  JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at    TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (week_start, district)
);

CREATE INDEX IF NOT EXISTS idx_district_daily_district
    ON district_daily (district, date DESC);
CREATE INDEX IF NOT EXISTS idx_weekly_forecast_week
    ON weekly_forecast (week_start DESC);
"""


def get_database_url() -> str | None:
    url = os.getenv("DATABASE_URL", "").strip()
    return url or None


def _connect():
    url = get_database_url()
    if not url:
        raise RuntimeError("DATABASE_URL environment variable is not set")
    import psycopg

    return psycopg.connect(url)


def ensure_schema() -> None:
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
        conn.commit()
    logger.info("PostgreSQL schema ensured (district_daily, weekly_forecast).")


def upsert_daily_df(df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    rows = []
    for r in df.itertuples(index=False):
        rows.append(
            (
                str(r.date)[:10],
                str(r.district),
                str(r.division),
                None if pd.isna(r.new_cases) else int(r.new_cases),
                None if pd.isna(r.new_deaths) else int(r.new_deaths),
                None if pd.isna(r.cumulative_cases) else int(r.cumulative_cases),
                None if pd.isna(r.cumulative_deaths) else int(r.cumulative_deaths),
                None if pd.isna(r.source_pdf) else str(r.source_pdf),
            )
        )

    sql = """
    INSERT INTO district_daily (
        date, district, division, new_cases, new_deaths,
        cumulative_cases, cumulative_deaths, source_pdf
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (date, district) DO UPDATE SET
        division = EXCLUDED.division,
        new_cases = EXCLUDED.new_cases,
        new_deaths = EXCLUDED.new_deaths,
        cumulative_cases = EXCLUDED.cumulative_cases,
        cumulative_deaths = EXCLUDED.cumulative_deaths,
        source_pdf = EXCLUDED.source_pdf;
    """
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
        conn.commit()
    return len(rows)


def upsert_weekly_forecast(payload: dict[str, Any]) -> int:
    rows = []
    for r in payload.get("districts", []):
        rows.append(
            (
                str(r["week_start"])[:10],
                str(r["district"]),
                str(r["division"]),
                float(r["lat"]),
                float(r["lon"]),
                None if not r.get("actual_week") else str(r["actual_week"])[:10],
                r.get("actual_cases"),
                float(r["pred_blend"]),
                float(r["pred_gbm"]),
                float(r["pred_persist"]),
                str(r["risk_level"]),
                json.dumps(r.get("reasons", []), ensure_ascii=False),
            )
        )

    sql = """
    INSERT INTO weekly_forecast (
        week_start, district, division, lat, lon, actual_week,
        actual_cases, pred_blend, pred_gbm, pred_persist, risk_level, reasons_json
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
    ON CONFLICT (week_start, district) DO UPDATE SET
        division = EXCLUDED.division,
        lat = EXCLUDED.lat,
        lon = EXCLUDED.lon,
        actual_week = EXCLUDED.actual_week,
        actual_cases = EXCLUDED.actual_cases,
        pred_blend = EXCLUDED.pred_blend,
        pred_gbm = EXCLUDED.pred_gbm,
        pred_persist = EXCLUDED.pred_persist,
        risk_level = EXCLUDED.risk_level,
        reasons_json = EXCLUDED.reasons_json,
        updated_at = NOW();
    """
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
        conn.commit()
    return len(rows)


def load_latest_forecast_from_db() -> dict[str, Any] | None:
    if not get_database_url():
        return None
    sql = """
    SELECT week_start, district, division, lat, lon, actual_week,
           actual_cases, pred_blend, pred_gbm, pred_persist, risk_level,
           reasons_json, updated_at
    FROM weekly_forecast
    WHERE week_start = (SELECT MAX(week_start) FROM weekly_forecast)
    ORDER BY district;
    """
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            fetched = cur.fetchall()

    if not fetched:
        return None

    latest_week = str(fetched[0][0])
    latest_obs_week = str(fetched[0][5]) if fetched[0][5] else latest_week
    updated_at = fetched[0][12].isoformat() if fetched[0][12] else ""
    districts = []
    for row in fetched:
        reasons_val = row[11]
        if isinstance(reasons_val, str):
            reasons_val = json.loads(reasons_val)
        districts.append(
            {
                "district": str(row[1]),
                "division": str(row[2]),
                "lat": float(row[3]) if row[3] is not None else 23.8103,
                "lon": float(row[4]) if row[4] is not None else 90.4125,
                "week_start": str(row[0]),
                "actual_week": str(row[5]) if row[5] else None,
                "actual_cases": None if row[6] is None else float(row[6]),
                "pred_blend": float(row[7]),
                "pred_gbm": float(row[8]),
                "pred_persist": float(row[9]),
                "risk_level": str(row[10]),
                "reasons": reasons_val or [],
            }
        )

    return {
        "generated_at": updated_at,
        "blend_weights": {"gbm": 0.5, "persistence": 0.5},
        "latest_week": latest_week,
        "latest_observed_week": latest_obs_week,
        "districts": districts,
    }


def migrate_from_csv_and_json() -> dict[str, int]:
    ensure_schema()
    daily_csv = DATA_DIR / "dengue_district_daily_observed.csv"
    forecasts_json = DATA_DIR / "forecasts_latest.json"

    daily_count = 0
    if daily_csv.exists():
        df_daily = pd.read_csv(daily_csv)
        daily_count = upsert_daily_df(df_daily)

    forecast_count = 0
    if forecasts_json.exists():
        payload = json.loads(forecasts_json.read_text(encoding="utf-8"))
        forecast_count = upsert_weekly_forecast(payload)

    logger.info(
        "Migrated %d daily rows and %d weekly forecast rows to PostgreSQL.",
        daily_count,
        forecast_count,
    )
    return {"daily_rows": daily_count, "forecast_rows": forecast_count}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(migrate_from_csv_and_json())
