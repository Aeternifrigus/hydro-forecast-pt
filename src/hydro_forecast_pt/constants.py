"""Rivers, gauges, plants and reporting facts."""
from pathlib import Path
from typing import Dict, List

RAW_DATA = Path(__file__).resolve().parents[2] / "data" / "raw"  # download cache

# FOEN gauge of each river. Rekingen (Rhine) is upstream of the Aare confluence, so
# Rhine and Aare flows are independent. Martina, the lowest Inn gauge, closed in
# February 2025, so the Inn uses Tarasp, where part of the flow is diverted.
RIVER_GAUGES: Dict[str, str] = {
    "rhine": "2143",  # Rekingen
    "aare": "2016",  # Brugg
    "rhone": "2174",  # Chancy
    "inn": "2265",  # Tarasp
    "ticino": "2020",  # Bellinzona
}

# One representative (lon, lat) inside each headwater catchment, for weather.
# Outlets sit in low valleys and would miss most of the snowpack.
BASIN_WEATHER_POINTS: Dict[str, tuple] = {
    "rhine": (9.10, 46.65),
    "aare": (8.10, 46.72),
    "rhone": (7.60, 46.20),
    "inn": (10.00, 46.60),
    "ticino": (8.80, 46.45),
}

# Gauges upstream of each river's main gauge: (station, place).
UPSTREAM_GAUGES: Dict[str, List[str]] = {
    "rhine": ["2288", "2044"],  # Neuhausen; Thur at Andelfingen
    "aare": ["2063", "2029", "2155"],  # Murgenthal; Bruegg; Emme at Wiler
    "rhone": ["2606", "2170", "2009"],  # Geneva; Arve at Geneva; Porte du Scex
    "inn": ["2403"],  # Cinuos-chel
    "ticino": ["2494"],  # Pollegio
}

# The four Swiss run-of-river units that ENTSO-E reports individually, and the
# rivers whose flow and weather are used to forecast them.
ROR_PLANTS: Dict[str, Dict] = {
    "rheinfelden": {"unit": "12W-0000000164-Z", "rivers": ["rhine", "aare"]},
    "laufenburg": {"unit": "12W-0000001719-4", "rivers": ["rhine", "aare"]},
    "amsteg": {"unit": "12W-0000000209-2", "rivers": ["aare", "ticino"]},
    "loetschen": {"unit": "12W-0000000072-5", "rivers": ["rhone", "aare"]},
}

# Capacity behind the ENTSO-E run-of-river series, in MW. Reporting widened on
# 2025-01-01 from ~600 MW of plants to most of the national fleet. The first
# figure is ENTSO-E's own installed capacity; the second is approximate (25.8% of
# ~16.5 GW in the BFE plant statistics) and only sets the scale.
ROR_REPORTING_CHANGE = "2025-01-01"
ROR_CAPACITY_MW: Dict[str, float] = {"before": 604.5, "after": 4250.0}

# Hours (UTC, end exclusive) when most run-of-river plants dropped out of the
# ENTSO-E feed: output fell by 1,500-2,200 MW in one hour and returned in one hour.
ROR_REPORTING_FAULTS = [
    ("2025-04-30 22:00", "2025-05-02 00:00"),
    ("2025-06-30 00:00", "2025-07-02 00:00"),
]
