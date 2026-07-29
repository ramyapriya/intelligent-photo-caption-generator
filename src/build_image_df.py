"""Build a DataFrame of all images in the data directory with EXIF metadata columns."""

from pathlib import Path

import pandas as pd
from PIL import Image
from PIL.ExifTags import GPSTAGS, TAGS


def dms_to_decimal(dms, ref: str) -> float:
    d, m, s = (float(x) for x in dms)
    decimal = d + m / 60 + s / 3600
    if ref in ("S", "W"):
        decimal = -decimal
    return round(decimal, 6)


def extract_exif(path: Path) -> dict:
    img = Image.open(path)
    raw = img._getexif() or {}
    tags = {TAGS.get(k, k): v for k, v in raw.items()}

    gps_raw = tags.get("GPSInfo", {})
    gps = {GPSTAGS.get(k, k): v for k, v in gps_raw.items()} if gps_raw else {}

    lat = (
        dms_to_decimal(gps["GPSLatitude"], gps["GPSLatitudeRef"])
        if "GPSLatitude" in gps
        else None
    )
    lon = (
        dms_to_decimal(gps["GPSLongitude"], gps["GPSLongitudeRef"])
        if "GPSLongitude" in gps
        else None
    )
    gps_altitude = float(gps["GPSAltitude"]) if "GPSAltitude" in gps else None

    width, height = img.size

    return {
        "file": path.name,
        "album": path.parent.name,
        "path": str(path),
        "width": width,
        "height": height,
        "datetime": tags.get("DateTimeOriginal") or tags.get("DateTime"),
        "make": tags.get("Make"),
        "model": tags.get("Model"),
        "software": tags.get("Software"),
        "orientation": tags.get("Orientation"),
        "exposure_time": float(tags["ExposureTime"]) if "ExposureTime" in tags else None,
        "f_number": float(tags["FNumber"]) if "FNumber" in tags else None,
        "iso": tags.get("ISOSpeedRatings"),
        "focal_length_mm": float(tags["FocalLength"]) if "FocalLength" in tags else None,
        "focal_length_35mm": tags.get("FocalLengthIn35mmFilm"),
        "flash": tags.get("Flash"),
        "white_balance": tags.get("WhiteBalance"),
        "exposure_program": tags.get("ExposureProgram"),
        "metering_mode": tags.get("MeteringMode"),
        "scene_capture_type": tags.get("SceneCaptureType"),
        "lat": lat,
        "lon": lon,
        "gps_altitude": gps_altitude,
    }


def build_image_df(data_dir: str | Path = "data") -> pd.DataFrame:
    """Return a DataFrame with one row per JPG image including EXIF columns."""
    data_dir = Path(data_dir)
    records = []
    for jpg in sorted(data_dir.glob("*/*.jpg")):
        try:
            records.append(extract_exif(jpg))
        except Exception:
            pass

    df = pd.DataFrame(records)
    if df.empty:
        return df
    df["datetime"] = pd.to_datetime(
        df["datetime"], format="%Y:%m:%d %H:%M:%S", errors="coerce"
    )
    return df


if __name__ == "__main__":
    df = build_image_df()
    print(f"Built dataframe with {len(df)} images and {len(df.columns)} columns.")
    print(df.head())
