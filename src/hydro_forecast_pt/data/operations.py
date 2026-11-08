"""Public Swiss storage reports, upstream gauges and time-stamped outage notices."""
import io
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..constants import ROR_PLANTS, UPSTREAM_GAUGES
from .river_client import RiverClient
from .discharge import supplement, weekly

CATALOG = "https://pubdb.bfe.admin.ch/de/sammlungen/energiestatistik-fuellungsgrad-der-speicherseen"
HISTORY = Path(__file__).resolve().parents[3] / "data/history"
REGIONS = ["wallis", "graubuenden", "ticino", "other", "swiss"]


class Reports(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = {}
        self.href = None

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.href = urljoin(CATALOG, dict(attrs).get("href") or "")
            self.label = ""

    def handle_data(self, data):
        if self.href:
            self.label += data

    def handle_endtag(self, tag):
        if tag == "a" and self.href:
            url = urlsplit(self.href)
            match = re.search(r"Speicherseen\s+(20\d\d)", self.label)
            if match and url.scheme == "https" and url.netloc == "pubdb.bfe.admin.ch" and "/download/" in url.path:
                self.links[int(match[1])] = self.href
            self.href = None


def parse_report(text, source):
    rows = []
    for part in re.split(r"(?=\b\d{2}\.\d{2}\.20\d\d\b)", text):
        if not re.match(r"^\d{2}\.\d{2}\.20\d\d", part):
            continue
        values = re.findall(r"(\d{1,3}[.,]\d+)\s*%", part)
        if len(values) < 5:
            continue
        date = pd.to_datetime(part[:10], format="%d.%m.%Y")
        levels = [float(v.replace(",", ".")) for v in values[:5]]
        if date.weekday() != 0 or max(levels) > 100 or not min(levels[:4]) <= levels[4] <= max(levels[:4]):
            raise ValueError(f"Invalid BFE storage row {date}")
        rows.append([date, *levels, source])
    if not rows:
        raise ValueError("No BFE weekly percentages parsed")
    return pd.DataFrame(rows, columns=["monday", *REGIONS, "source"]).set_index("monday")


def reservoir_history(end, refresh=True):
    stored = pd.read_csv(HISTORY / "reservoirs.csv", index_col=0, parse_dates=True)
    if refresh:
        from pypdf import PdfReader
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
                                                              status_forcelist=[429, 502, 503, 504])))

        def get(url):
            result = session.get(url, timeout=(10, 60))
            result.raise_for_status()
            return result.content

        parser = Reports()
        parser.feed(get(CATALOG).decode("utf-8"))
        for year in range(stored.index.max().year, end.year + 1):
            if year not in parser.links:
                continue
            url = parser.links[year]
            pdf = PdfReader(io.BytesIO(get(url)))
            report = parse_report("\n".join(p.extract_text(extraction_mode="layout") for p in pdf.pages[:2]), url)
            stored = pd.concat([stored, report.loc[report.index > stored.index.max()]])
    stored = stored.sort_index().loc[:end]
    if stored.index.has_duplicates or end - stored.index.max() > pd.Timedelta(days=14):
        raise ValueError("Duplicate or stale BFE reservoir history")
    return stored


def storage_features(history):
    # Reports are dated Monday 00:00. Wait until the following Sunday issue.
    out = history[REGIONS].copy().add_prefix("storage_")
    out.index += pd.Timedelta(days=6)
    return out


def gauge_features(hourly):
    groups = hourly.resample("W-SUN")
    weekly = groups.mean().where(groups.count() >= 144)
    return weekly.rename(columns=lambda c: c if c.startswith("up_") else "gauge_" + c)


# ENTSO-E installed capacity per production unit, Swiss bidding zone, 2026.
# Generation-unit identifiers in ROR_PLANTS remain authoritative for measurements.
PRODUCTION_UNITS = {
    "12W-0000000080-7": "rheinfelden", "12W-0000001690-4": "laufenburg",
    "12W-0000000849-U": "amsteg", "12W-0000000797-L": "loetschen",
}


def unit_code(row, kind):
    dim = row.get("businessDimensionMap") or {}
    unit = row.get(kind+"UnitEic") or row.get(kind+"Unit") or dim.get(kind.upper()+"_UNIT")
    if isinstance(unit, dict):
        unit = unit.get("eic") or unit.get("code")
    return unit if isinstance(unit, str) else None


def notice_rows(payload):
    """Only use explicit unit IDs, event timestamps and publication times."""
    units = {p["unit"]: name for name, p in ROR_PLANTS.items()}
    for row in payload:
        if not isinstance(row, dict):
            continue
        unit = unit_code(row, "generation")
        production = unit_code(row, "production")
        plant = units.get(unit) if unit else PRODUCTION_UNITS.get(production)
        if not plant or (production in PRODUCTION_UNITS and PRODUCTION_UNITS[production] != plant):
            continue
        scope = "generation" if unit else "production"
        interval = row.get("timeInterval") or row.get("unavailabilityTimeInterval") or {}
        start = interval.get("from") or row.get("startDate")
        stop = interval.get("to") or row.get("endDate")
        published = row.get("publicationDateTime") or row.get("publicationDate") or row.get("publishedAt")
        event = row.get("mRID") or row.get("mrid") or row.get("documentId")
        status = str(row.get("status", row.get("documentStatus", ""))).lower()
        if not event or status not in {"active", "a05", "cancelled", "canceled", "withdrawn", "a09", "a13"}:
            continue
        live = status in {"active", "a05"}
        if not published or (live and not (start and stop)):
            continue
        dates = [pd.Timestamp(t) for t in (published, start, stop)] if live else [pd.Timestamp(published)] * 3
        if any(t.tzinfo is None for t in dates) or (live and dates[2] <= dates[1]):
            continue
        # A partial derating and an unavailable-MW value are not full closures.
        capacity = row.get("availableCapacity")
        full = (str(row.get("unitOfMeasure", "")).upper() in {"MW", "MAW"}
                and re.fullmatch(r"0(?:[.]0+)?", str(capacity)) is not None)
        yield (plant, str(event), *[t.tz_convert("UTC") for t in dates], live, full and live, scope, unit or production)


def outages(client, end):
    scraper = client._scraper_class()
    rows = []
    left = pd.Timestamp("2022-01-01", tz="UTC")
    limit = end.tz_localize("UTC") + pd.Timedelta(weeks=6)
    while left < limit:
        right = min(left + pd.Timedelta(days=90), limit)
        for offset in range(0, 10000, 100):
            try:
                response = scraper.outages_unavailability_in_transmission_grid(
                    left.to_pydatetime(), right.to_pydatetime(), item_index=offset, page_size=100)
            except Exception as exc:
                # The vendored scraper and tls-client each have custom exceptions.
                raise RuntimeError(f"Outage request failed: {type(exc).__name__}") from exc
            if response.status_code != 200:
                raise RuntimeError(f"Outage HTTP {response.status_code}")
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Expected an outage overview object")
            page = next((data[k] for k in ("instanceList", "intervalList", "itemList", "outageList")
                         if isinstance(data.get(k), list)), None)
            if page is None:
                raise ValueError(f"Unknown outage response fields {list(data)[:12]}")
            rows.extend(notice_rows(page))
            if len(page) < 100:
                break
        else:
            raise ValueError("Outage pagination did not end")
        left = right
    return pd.DataFrame(rows, columns=NOTICE_COLUMNS).drop_duplicates()


NOTICE_COLUMNS = ["plant", "event", "published", "start", "end", "active", "full", "scope", "eic"]


def closed_fraction(intervals, left, right):
    """Union of confirmed zero-capacity intervals inside one local delivery week."""
    cursor, closed = left, pd.Timedelta(0)
    for start, end in sorted(intervals):
        start, end = max(start, cursor), min(end, right)
        if end > start:
            closed += end - start
            cursor = end
    return closed / (right - left)


def notice_features(notices, issues):
    result = pd.DataFrame(index=issues)
    edges = pd.date_range(issues.min() + pd.Timedelta(days=1), end=issues.max() + pd.Timedelta(days=43),
                          freq="W-MON", tz="Europe/Zurich").tz_convert("UTC")
    for plant, group in notices.groupby("plant"):
        ordered = group.sort_values("published")
        if ordered.duplicated(["event", "published"]).any():
            raise ValueError("Ambiguous notice revisions")
        flags = np.zeros((len(issues), 6), dtype=int)
        fractions = np.zeros_like(flags, dtype=float)
        for i, issue in enumerate(issues):
            cutoff = (issue + pd.Timedelta(days=1)).tz_localize("Europe/Zurich").tz_convert("UTC")
            if cutoff < ordered.published.min():
                continue
            latest = ordered[ordered.published < cutoff].drop_duplicates("event", keep="last")
            active = latest[latest.active & (latest.end > cutoff)]
            if active.empty:
                continue
            week = edges.get_loc(cutoff)
            for h in range(6):
                left, right = edges[week+h:week+h+2]
                included = active[(active.start < right) & (active.end > left)]
                flags[i, h] = int(len(included) > 0)
                full = included[included.full]
                fractions[i, h] = closed_fraction(zip(full.start, full.end), left, right)
        for h in range(6):
            result[f"notice_{plant}_{h+1}"] = flags[:, h]
            result[f"shutdown_{plant}_{h+1}"] = fractions[:, h]
    return result


def collect(table, end, client):
    """Return enriched inputs and explicit source health. Missing notices are never an all-clear."""
    audit = {}
    try:
        storage = reservoir_history(end)
        audit["storage"] = str(storage.index.max().date())
    except Exception as exc:  # PDF reader errors can also require the dated fallback
        storage = reservoir_history(end, refresh=False)
        audit["storage"] = f"bundled through {storage.index.max().date()} ({type(exc).__name__})"
    levels = storage_features(storage)
    if levels.reindex(table.index).iloc[-1].isna().any():
        raise ValueError("Missing prior-week BFE reservoir levels")
    table = table.join(levels)
    river = RiverClient()
    hourly = gauge_features(river.fetch_hourly("2022-01-01", end))
    gauges = supplement(hourly, table.index)
    audit["annual_weeks_added"] = int(gauges.count().sum()-hourly.reindex(table.index).count().sum())
    # Bring the scheduled generation inputs in line with the historical main gauges.
    historical = weekly(pd.read_parquet(HISTORY / "river_daily.parquet")).add_prefix("gauge_")
    before = gauges.count().sum()
    gauges = gauges.fillna(historical)
    audit["historical_main_weeks_added"] = int(gauges.count().sum()-before)
    # A missing hourly interval can be recovered from a complete daily archive.
    recent = gauges.filter(like="up_").tail(13)
    if recent.isna().any().any():
        try:
            daily = river.upstream_daily(recent.index[0]-pd.Timedelta(days=6), end)
            before = gauges.count().sum()
            gauges = gauges.fillna(weekly(daily))
            audit["recent_daily_weeks_added"] = int(gauges.count().sum()-before)
        except (RuntimeError, ValueError, requests.RequestException) as exc:
            audit["daily_refresh"] = type(exc).__name__
    audit["upstream_missing_last_13"] = gauges.filter(like="up_").tail(13).isna().sum().to_dict()
    if gauges.filter(like="up_").reindex(table.index).iloc[-1].count() < 5:
        raise ValueError("Insufficient recent upstream gauges")
    audit["gauges"] = str(gauges.dropna(how="all").index.max().date())
    table = table.join(gauges)
    try:
        notices = outages(client, end)
        audit["outages"] = f"{len(notices)} usable revisions" if len(notices) else "unavailable: no verified notices"
        table = table.join(notice_features(notices, table.index))
        audit["full_closure_revisions"] = int((notices.full & notices.active).sum()) if len(notices) else 0
        audit["events"] = json.loads(
            notices.to_json(orient="records", date_format="iso"))
    except (ValueError, TypeError, KeyError, RuntimeError, AttributeError, requests.RequestException, OSError) as exc:
        audit["outages"] = f"unavailable: {type(exc).__name__}"
    return table, audit


def operational_features(table, target):
    rivers = UPSTREAM_GAUGES if target == "ror_cf" else ROR_PLANTS[target[6:]]["rivers"]
    cols = ["storage_swiss"]
    for r in rivers:
        cols.append("gauge_" + r)
        cols.extend("up_" + s for s in UPSTREAM_GAUGES[r])
        cols.append("storage_" + {"rhone": "wallis", "inn": "graubuenden", "ticino": "ticino"}.get(r, "other"))
    if target.startswith("plant_"):
        cols.extend(c for c in table if c.startswith("notice_" + target[6:] + "_"))
    return table[[c for c in dict.fromkeys(cols) if c in table]]


def main():
    """Download only the operational inputs for inspection before training."""
    from ..constants import RAW_DATA
    from .entsoe_client import EntsoeClient

    end = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=4)
    end -= pd.Timedelta(days=end.weekday())
    issues = pd.date_range("2016-01-03", end, freq="W-SUN", name="week_end")
    frame, audit = collect(pd.DataFrame(index=issues), end, EntsoeClient())
    RAW_DATA.mkdir(exist_ok=True, parents=True)
    frame.to_csv(RAW_DATA / "operations.csv")
    (RAW_DATA / "sources.json").write_text(json.dumps(audit, indent=2))
    print(audit)


if __name__ == "__main__":
    main()
