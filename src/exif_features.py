"""
EXIF feature selection: load pre-built metadata.json and produce structured
meta_anchors for use in the caption pipeline.

Public API
----------
load_metadata(json_path)          -> dict[str, dict]  (keyed by absolute path)
meta_anchors_for_image(path, ...) -> {"date": str|None, "place": str|None,
                                      "city": str, "country": str, "cc": str}
get_datetime_for_image(path, ...) -> datetime | None
aggregate_date_anchor(datetimes)  -> str | None
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional
from config import METADATA_JSON_PATH
from reverse_geocode import reverse_geocode

# ---------------------------------------------------------------------------
# A) Load metadata.json
# ---------------------------------------------------------------------------


def load_metadata(json_path: str | Path | None = None) -> dict[str, dict]:
    """Load metadata.json and return a lookup keyed by absolute image path."""
    target = Path(json_path) if json_path else METADATA_JSON_PATH
    with open(target, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# B) Internal helpers
# ---------------------------------------------------------------------------


def parse_dt(value: str) -> datetime | None:
    """Parse ISO datetime string; return None on failure or pre-epoch."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
        return None if dt.year <= 1970 else dt
    except ValueError:
        return None


def format_date_anchor(dt: datetime) -> str:
    """Format datetime as 'D Month YYYY', e.g. '14 September 2018'."""
    return dt.strftime("%-d %B %Y")


def resolve_path(image_path: str) -> str:
    """Return the absolute path string, resolving relative paths."""
    return str(Path(image_path).resolve())


# ---------------------------------------------------------------------------
# C) Album name parsing
# ---------------------------------------------------------------------------

SEASON_WORDS = {"summer", "winter", "spring", "autumn", "fall"}
RELATIONSHIP_WORDS = {
    "grandkids", "grandchildren", "family", "friends",
    "kids", "children", "couples", "couple",
}
SEASON_CANONICAL = {
    "summer": "Summer", "winter": "Winter",
    "spring": "Spring", "autumn": "Autumn", "fall": "Autumn",
}
ALBUM_SKIP = {
    "a", "an", "the", "at", "in", "on", "with", "and", "or", "of", "day", "days",
}


def parse_album(album: str) -> dict:
    """
    Split a kebab/underscore-cased album name into structured signals.

    Returns
    -------
    season        : "Summer" | "Winter" | ... | None
    relationship  : "grandkids" | "family" | ... | None  (first match)
    album_anchors : remaining words useful for scene detection
                    e.g. ["beach"] or ["birthday", "garden", "party"]
    """
    words = re.sub(r"[-_]", " ", album).lower().split()
    season = next((SEASON_CANONICAL[w] for w in words if w in SEASON_WORDS), None)
    relationship = next((w for w in words if w in RELATIONSHIP_WORDS), None)
    scene_words = [
        w for w in words
        if w not in SEASON_WORDS
        and w not in RELATIONSHIP_WORDS
        and w not in ALBUM_SKIP
    ]
    return {"season": season, "relationship": relationship, "album_anchors": scene_words}


# ---------------------------------------------------------------------------
# D) Per-image meta_anchors
# ---------------------------------------------------------------------------


def get_datetime_for_image(
    image_path: str,
    lookup: dict[str, dict] | None = None,
) -> datetime | None:
    """Return the parsed datetime for an image, or None if missing/invalid."""
    if lookup is None:
        lookup = load_metadata()
    row = lookup.get(resolve_path(image_path)) or lookup.get(image_path)
    if row is None:
        return None
    return parse_dt(row.get("datetime", ""))


def meta_anchors_for_image(
    image_path: str,
    lookup: dict[str, dict] | None = None,
) -> dict:
    """
    Return meta_anchors for a single image.

    Keys
    ----
    date          : str | None  –  e.g. "14 September 2018"
    place         : str | None  –  e.g. "Bondi Beach, Australia"
    city          : str  –  city/town name (empty string if unavailable)
    country       : str  –  country display name (empty string if unavailable)
    cc            : str  –  ISO-3166-1 alpha-2 country code
    season        : "Summer" | "Winter" | ... | None
    relationship  : "grandkids" | "family" | ... | None
    album_anchors : remaining words useful for scene detection
                    e.g. ["beach"] or ["birthday", "garden", "party"]
    """
    if lookup is None:
        lookup = load_metadata()
    row = lookup.get(resolve_path(image_path)) or lookup.get(image_path)
    if row is None:
        return {
            "date": None, "place": None,
            "city": "", "country": "", "cc": "",
            "season": None, "relationship": None, "album_anchors": [],
        }

    # --- Timestamp ---
    dt = parse_dt(row.get("datetime", ""))
    date_anchor = format_date_anchor(dt) if dt else None

    # --- GPS validation + reverse geocoding ---
    place_anchor = None
    city = country = cc = ""
    try:
        lat = float(row["lat"]) if row.get("lat") else None
        lon = float(row["lon"]) if row.get("lon") else None
    except (ValueError, TypeError):
        lat = lon = None

    if lat is not None and lon is not None:
        # Reject (0,0) and out-of-range coordinates
        if (lat == 0.0 and lon == 0.0) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            lat = lon = None

    if lat is not None and lon is not None:
        geo = reverse_geocode(lat, lon)
        city    = geo.get("city", "")
        country = geo.get("country", "")
        cc      = geo.get("country_code", "")
        place_anchor = geo.get("place_str") or None

    # --- Album name signals ---
    album_signals = parse_album(row.get("album", "") or "")

    return {
        "date":    date_anchor,
        "place":   place_anchor,
        "city":    city,
        "country": country,
        "cc":      cc,
        **album_signals,
    }


# ---------------------------------------------------------------------------
# E) Date aggregation across multiple images
# ---------------------------------------------------------------------------


def aggregate_date_anchor(datetimes: list[datetime | None]) -> str | None:
    """
    Collapse a list of per-image datetimes into a single display string.

    Rules (in priority order)
    -------------------------
    All same day          → "14 September 2018"
    All same month        → "September 2018"
    Two months, same year → "September–October 2018"
    All same year         → "2018"
    Else                  → None
    """
    valid = [dt for dt in datetimes if dt is not None]
    if not valid:
        return None

    days   = {(dt.year, dt.month, dt.day) for dt in valid}
    months = {(dt.year, dt.month) for dt in valid}
    years  = {dt.year for dt in valid}

    if len(days) == 1:
        return format_date_anchor(valid[0])

    if len(months) == 1:
        return valid[0].strftime("%B %Y")

    if len(years) == 1:
        sorted_months = sorted(months)
        if len(sorted_months) == 2:
            m1 = datetime(sorted_months[0][0], sorted_months[0][1], 1).strftime("%B")
            m2 = datetime(sorted_months[1][0], sorted_months[1][1], 1).strftime("%B")
            return f"{m1}–{m2} {sorted_months[0][0]}"
        return str(valid[0].year)

    sorted_years = sorted(years)
    if sorted_years[-1] - sorted_years[0] <= 1:
        return f"{sorted_years[0]}–{sorted_years[-1]}"
    return None
