"""
Reverse geocoding: (lat, lon) → coarse place string for caption use.

Design decisions (per spec §4, §5, §8):
- Offline library (reverse_geocoder) — no external API calls, no raw coordinate leakage
- Coordinates rounded to 2 decimal places (~1 km) before caching and lookup
- Returns city + country at coarse granularity; never street/postcode/exact POI
- In-memory cache with optional JSON disk persistence
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import reverse_geocoder as rg

# ---------------------------------------------------------------------------
# Country code → display name (ISO-3166-1 alpha-2, common set)
# ---------------------------------------------------------------------------

CC_TO_COUNTRY: dict[str, str] = {
    "AD": "Andorra",       "AE": "UAE",           "AF": "Afghanistan",
    "AG": "Antigua",       "AL": "Albania",        "AM": "Armenia",
    "AO": "Angola",        "AR": "Argentina",      "AT": "Austria",
    "AU": "Australia",     "AZ": "Azerbaijan",     "BA": "Bosnia",
    "BB": "Barbados",      "BD": "Bangladesh",     "BE": "Belgium",
    "BF": "Burkina Faso",  "BG": "Bulgaria",       "BH": "Bahrain",
    "BJ": "Benin",         "BN": "Brunei",         "BO": "Bolivia",
    "BR": "Brazil",        "BS": "Bahamas",        "BT": "Bhutan",
    "BW": "Botswana",      "BY": "Belarus",        "BZ": "Belize",
    "CA": "Canada",        "CD": "DR Congo",       "CF": "CAR",
    "CG": "Congo",         "CH": "Switzerland",    "CI": "Ivory Coast",
    "CL": "Chile",         "CM": "Cameroon",       "CN": "China",
    "CO": "Colombia",      "CR": "Costa Rica",     "CU": "Cuba",
    "CV": "Cape Verde",    "CY": "Cyprus",         "CZ": "Czech Republic",
    "DE": "Germany",       "DJ": "Djibouti",       "DK": "Denmark",
    "DM": "Dominica",      "DO": "Dominican Rep.", "DZ": "Algeria",
    "EC": "Ecuador",       "EE": "Estonia",        "EG": "Egypt",
    "ER": "Eritrea",       "ES": "Spain",          "ET": "Ethiopia",
    "FI": "Finland",       "FJ": "Fiji",           "FR": "France",
    "GA": "Gabon",         "GB": "UK",             "GD": "Grenada",
    "GE": "Georgia",       "GH": "Ghana",          "GM": "Gambia",
    "GN": "Guinea",        "GQ": "Equatorial Guinea", "GR": "Greece",
    "GT": "Guatemala",     "GW": "Guinea-Bissau",  "GY": "Guyana",
    "HN": "Honduras",      "HR": "Croatia",        "HT": "Haiti",
    "HU": "Hungary",       "ID": "Indonesia",      "IE": "Ireland",
    "IL": "Israel",        "IN": "India",          "IQ": "Iraq",
    "IR": "Iran",          "IS": "Iceland",        "IT": "Italy",
    "JM": "Jamaica",       "JO": "Jordan",         "JP": "Japan",
    "KE": "Kenya",         "KG": "Kyrgyzstan",     "KH": "Cambodia",
    "KI": "Kiribati",      "KM": "Comoros",        "KN": "St Kitts",
    "KP": "North Korea",   "KR": "South Korea",    "KW": "Kuwait",
    "KZ": "Kazakhstan",    "LA": "Laos",           "LB": "Lebanon",
    "LC": "St Lucia",      "LI": "Liechtenstein",  "LK": "Sri Lanka",
    "LR": "Liberia",       "LS": "Lesotho",        "LT": "Lithuania",
    "LU": "Luxembourg",    "LV": "Latvia",         "LY": "Libya",
    "MA": "Morocco",       "MC": "Monaco",         "MD": "Moldova",
    "ME": "Montenegro",    "MG": "Madagascar",     "MH": "Marshall Is.",
    "MK": "North Macedonia", "ML": "Mali",         "MM": "Myanmar",
    "MN": "Mongolia",      "MR": "Mauritania",     "MT": "Malta",
    "MU": "Mauritius",     "MV": "Maldives",       "MW": "Malawi",
    "MX": "Mexico",        "MY": "Malaysia",       "MZ": "Mozambique",
    "NA": "Namibia",       "NE": "Niger",          "NG": "Nigeria",
    "NI": "Nicaragua",     "NL": "Netherlands",    "NO": "Norway",
    "NP": "Nepal",         "NR": "Nauru",          "NZ": "New Zealand",
    "OM": "Oman",          "PA": "Panama",         "PE": "Peru",
    "PG": "Papua New Guinea", "PH": "Philippines", "PK": "Pakistan",
    "PL": "Poland",        "PT": "Portugal",       "PW": "Palau",
    "PY": "Paraguay",      "QA": "Qatar",          "RO": "Romania",
    "RS": "Serbia",        "RU": "Russia",         "RW": "Rwanda",
    "SA": "Saudi Arabia",  "SB": "Solomon Is.",    "SC": "Seychelles",
    "SD": "Sudan",         "SE": "Sweden",         "SG": "Singapore",
    "SI": "Slovenia",      "SK": "Slovakia",       "SL": "Sierra Leone",
    "SM": "San Marino",    "SN": "Senegal",        "SO": "Somalia",
    "SR": "Suriname",      "ST": "São Tomé",       "SV": "El Salvador",
    "SY": "Syria",         "SZ": "Eswatini",       "TD": "Chad",
    "TG": "Togo",          "TH": "Thailand",       "TJ": "Tajikistan",
    "TL": "Timor-Leste",   "TM": "Turkmenistan",   "TN": "Tunisia",
    "TO": "Tonga",         "TR": "Turkey",         "TT": "Trinidad",
    "TV": "Tuvalu",        "TZ": "Tanzania",       "UA": "Ukraine",
    "UG": "Uganda",        "US": "USA",            "UY": "Uruguay",
    "UZ": "Uzbekistan",    "VA": "Vatican",        "VC": "St Vincent",
    "VE": "Venezuela",     "VN": "Vietnam",        "VU": "Vanuatu",
    "WS": "Samoa",         "YE": "Yemen",          "ZA": "South Africa",
    "ZM": "Zambia",        "ZW": "Zimbabwe",
}


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

CACHE: dict[str, dict] = {}
CACHE_PATH = Path(__file__).parent.parent / "data" / "geocode_cache.json"


def load_cache() -> None:
    if CACHE_PATH.exists():
        try:
            CACHE.update(json.loads(CACHE_PATH.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass


def save_cache() -> None:
    try:
        CACHE_PATH.write_text(json.dumps(CACHE, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


load_cache()


# ---------------------------------------------------------------------------
# Geocoding
# ---------------------------------------------------------------------------


def reverse_geocode(lat: float, lon: float) -> dict:
    """
    Reverse-geocode a coordinate pair to a coarse place dict.

    Returns
    -------
    {
        "city":         "Bondi Beach",
        "country":      "Australia",
        "country_code": "AU",
        "place_str":    "Bondi Beach, Australia",
    }
    All values are empty string if geocoding failed.

    Privacy: coordinates are rounded to 2 d.p. (~1 km) before lookup/cache.
    """
    lat_r = round(lat, 2)
    lon_r = round(lon, 2)
    key = f"{lat_r}_{lon_r}"

    if key in CACHE:
        return CACHE[key]

    try:
        result = rg.search([(lat_r, lon_r)], verbose=False)[0]
        city = result.get("name", "").strip()
        cc = result.get("cc", "").strip()
        country = CC_TO_COUNTRY.get(cc, cc)
        place_str = f"{city}, {country}" if city else country
    except Exception:
        city = country = cc = place_str = ""

    entry = {
        "city": city,
        "country": country,
        "country_code": cc,
        "place_str": place_str,
    }
    CACHE[key] = entry
    save_cache()
    return entry
