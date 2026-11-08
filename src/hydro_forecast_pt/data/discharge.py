"""Fill missing flow weeks from FOEN observations, preserving measured hourly aggregates."""
import calendar
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..constants import UPSTREAM_GAUGES

HISTORY = Path(__file__).resolve().parents[3] / "data/history/upstream_weekly.csv"
URL = "https://www.hydrodaten.admin.ch/documents/Jahrestabellen/{station}Q_{year:02d}.pdf"


def annual_daily(text, station, year):
    """Parse complete, aligned calendar months and reconcile against the printed means."""
    if not re.search(rf"\b{station}\b", text) or not re.search(rf"\b{year}\b", text) or "Abfluss" not in text:
        raise ValueError("Station, parameter or year mismatch")
    body, separator, footer = text.partition("Monatsmittel")
    if not separator:
        raise ValueError("Missing monthly discharge means")
    means = None
    for line in footer.splitlines()[:12]:
        numbers = re.findall(r"(?<!\S)\d+(?:\.\d+)?(?=\s|$)", line)
        if len(numbers) == 12:
            means = np.array(numbers, dtype=float)
            break
    if means is None:
        raise ValueError("Need a completed annual FOEN table")
    rows = {}
    for line in body.splitlines():
        cells = [v for v in line.split() if v not in ("+", "-", "−")]
        if not cells or not cells[0].isdigit() or cells[-1] != cells[0]:
            continue
        day = int(cells[0])
        if not 1 <= day <= 31:
            continue
        months = [m for m in range(1, 13) if calendar.monthrange(year, m)[1] >= day]
        if len(cells) != len(months)+2:
            continue
        for month, value in zip(months, cells[1:-1]):
            if re.fullmatch(r"\d+(?:\.\d+)?", value):
                rows[pd.Timestamp(year, month, day)] = float(value)
    daily = pd.Series(rows, dtype=float).reindex(pd.date_range(f"{year}-01-01", f"{year}-12-31"))
    monthly = daily.resample("MS")
    valid = (monthly.mean()-means).abs() <= np.maximum(.55, means*.012)
    valid &= monthly.count() == valid.index.days_in_month
    if not valid.any():
        raise ValueError("No complete months matched FOEN totals")
    return daily.loc[daily.index.month.isin(valid[valid].index.month)]


def fetch_annual(station, year):
    from pypdf import PdfReader
    url = URL.format(station=station, year=year % 100)
    response = requests.get(url, timeout=(5, 30))
    response.raise_for_status()
    pdf = PdfReader(io.BytesIO(response.content))
    return annual_daily(pdf.pages[0].extract_text(extraction_mode="layout"), station, year)


def weekly(daily):
    if not daily.index.is_unique:
        raise ValueError("Duplicate daily observations")
    valid = daily.where(np.isfinite(daily) & (daily >= 0))
    groups = valid.resample("W-SUN")
    return groups.mean().where(groups.count() == 7)


def supplement(gauges, index, history=HISTORY):
    original = gauges.reindex(index)
    archive = pd.read_csv(history, index_col="week_end", parse_dates=True)
    permitted = {"up_"+s for ids in UPSTREAM_GAUGES.values() for s in ids}
    if not set(archive).issubset(permitted) or not archive.index.is_unique or (archive.index.day_of_week != 6).any():
        raise ValueError("Invalid upstream archive")
    if (archive < 0).any().any() or np.isinf(archive.to_numpy()).any():
        raise ValueError("Invalid upstream discharge")
    return original.fillna(archive)


def build_archive(first, last, output):
    """Optional historical refresh. Skip unavailable reports and retain existing values."""
    prior = pd.read_csv(HISTORY, index_col="week_end", parse_dates=True)
    additions = {}
    for stations in UPSTREAM_GAUGES.values():
        for station in stations:
            parts = []
            for year in range(first, last+1):
                try:
                    parts.append(fetch_annual(station, year))
                except Exception as exc:
                    print(f"Skipped {station} {year} ({type(exc).__name__})")
            if parts:
                additions["up_"+station] = weekly(pd.concat(parts))
    if not additions:
        raise RuntimeError("No validated discharge tables")
    result = prior.combine_first(pd.DataFrame(additions)).dropna(how="all")
    result.to_csv(output, index_label="week_end", float_format="%.6f")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_archive(args.first, args.last, args.output)
