#!/usr/bin/env python3
"""
evaluate.py — Evaluation script for the photo caption pipeline.

Metrics
-------
From README:
  1. anchor_coverage      – % finals containing >= 1 of the top-5 Rekognition anchors
  2. generic_rate         – % finals matching generic-only patterns ("Memories", etc.)
  3. date_usage_rate      – % finals containing the year when EXIF date is present
  4. place_usage_rate     – % finals containing city or country when GPS is present

Additional:
  5. metadata_enriched    – % finals that include date OR place (overall enrichment)
  6. scene_detect_rate    – % images where a scene is detected from Rekognition anchors
  7. template_rate        – % finals whose core matches a known scene template
  8. word_count           – distribution: min / p25 / median / p75 / max / mean
  9. caption_uniqueness   – unique final captions ÷ total images
 10. mean_anchor_quality  – avg fraction of anchors that are non-generic (meaningful)

All metrics are reported globally and broken down per album.

Usage:
    python evaluate.py                         # uses default DATA_DIR=/workspace/data
    python evaluate.py --data_dir /path/to/data
    python evaluate.py --data_dir /path/to/data --per_album
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from statistics import mean, median, quantiles
from typing import Optional

# src modules use bare imports, so add src/ to the path
_SRC = Path(__file__).parent / "src"
sys.path.insert(0, str(_SRC))

from config import GENERIC_LABELS, SCENE_TEMPLATES
from exif_features import load_metadata, meta_anchors_for_image
from pipeline import process_image
from utils import detect_scene, meaningful_anchors

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

# Matches truly generic final captions (i.e. the pipeline produced nothing useful)
_GENERIC_CAPTION = re.compile(
    r"^\s*(a\s+)?(person|people|man|woman|group|outdoor|outdoors|nature|memories)\s*$",
    re.IGNORECASE,
)

# Matches a 4-digit year anywhere in the caption (proxy for date presence)
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")

# Matches common month names (proxy for date presence when only month+year is embedded)
_MONTH_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\b",
    re.IGNORECASE,
)

# All template cores in lowercase for substring matching
_TEMPLATE_CORES = {v.lower() for v in SCENE_TEMPLATES.values()}


# ---------------------------------------------------------------------------
# Per-image feature extraction
# ---------------------------------------------------------------------------


def extract(image_path: str, metadata: dict) -> dict:
    """
    Run the pipeline on one image and return a flat dict of features used
    for metric computation.
    """
    meta = meta_anchors_for_image(image_path, metadata)
    _, raw, final, anchors = process_image(image_path, meta)

    final_lower = final.lower()

    # --- anchor coverage (top-5 meaningful anchors) ---
    # Use non-generic anchors only: generic labels like "human" / "person" /
    # "clothing" are never reflected in captions, so including them in the
    # denominator produces systematically low scores.
    useful_anchors = meaningful_anchors(anchors)
    top5 = useful_anchors[:5] if useful_anchors else anchors[:5]
    anchor_hit = any(a.lower() in final_lower for a in top5)

    # --- generic rate ---
    is_generic = bool(_GENERIC_CAPTION.match(final.strip()))

    # --- date usage ---
    exif_date: Optional[str] = meta.get("date")
    has_exif_date = exif_date is not None
    if has_exif_date:
        year = exif_date.split()[-1]  # "14 September 2018" → "2018"
        date_used = year in final or bool(_MONTH_RE.search(final))
    else:
        date_used = False

    # --- place usage ---
    city: str = meta.get("city", "")
    country: str = meta.get("country", "")
    has_gps = bool(city or country)
    if has_gps:
        place_used = (
            (city and city.lower() in final_lower)
            or (country and country.lower() in final_lower)
        )
    else:
        place_used = False

    # --- metadata enriched (date OR place present in caption) ---
    metadata_enriched = bool(_YEAR_RE.search(final) or _MONTH_RE.search(final) or
                             (city and city.lower() in final_lower) or
                             (country and country.lower() in final_lower))

    # --- scene detection ---
    scene = detect_scene(anchors)
    scene_detected = scene is not None

    # --- template rate ---
    # A caption is template-derived if any known template core appears verbatim in it
    is_template = any(core in final_lower for core in _TEMPLATE_CORES)

    # --- word count ---
    word_count = len(final.split())

    # --- anchor quality ---
    useful = meaningful_anchors(anchors)
    anchor_quality = len(useful) / len(anchors) if anchors else 0.0

    return {
        "image_path":        image_path,
        "album":             Path(image_path).parent.name,
        "final_caption":     final,
        "anchors":           anchors,
        "exif_date":         exif_date,
        "exif_place":        meta.get("place"),
        # booleans
        "anchor_hit":        anchor_hit,
        "is_generic":        is_generic,
        "has_exif_date":     has_exif_date,
        "date_used":         date_used,
        "has_gps":           has_gps,
        "place_used":        place_used,
        "metadata_enriched": metadata_enriched,
        "scene_detected":    scene_detected,
        "is_template":       is_template,
        # scalars
        "word_count":        word_count,
        "anchor_quality":    anchor_quality,
    }


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def compute_metrics(rows: list[dict]) -> dict:
    """Aggregate a list of per-image feature dicts into metric values."""
    n = len(rows)
    if n == 0:
        return {}

    def pct(vals: list[bool]) -> float:
        return 100.0 * sum(vals) / len(vals) if vals else 0.0

    # Anchor coverage
    anchor_coverage = pct([r["anchor_hit"] for r in rows])

    # Generic rate
    generic_rate = pct([r["is_generic"] for r in rows])

    # Date usage (denominator = images where EXIF date is present)
    date_rows = [r for r in rows if r["has_exif_date"]]
    date_usage_rate = pct([r["date_used"] for r in date_rows]) if date_rows else None

    # Place usage (denominator = images where GPS is present)
    gps_rows = [r for r in rows if r["has_gps"]]
    place_usage_rate = pct([r["place_used"] for r in gps_rows]) if gps_rows else None

    # Metadata enriched (any date or place in caption, over all images)
    metadata_enriched = pct([r["metadata_enriched"] for r in rows])

    # Scene detection rate
    scene_detect_rate = pct([r["scene_detected"] for r in rows])

    # Template rate
    template_rate = pct([r["is_template"] for r in rows])

    # Word count distribution
    wc = sorted(r["word_count"] for r in rows)
    wc_mean = mean(wc)
    wc_median = median(wc)
    wc_q = quantiles(wc, n=4) if len(wc) >= 4 else [wc[0], wc[-1], wc[-1]]

    # Caption uniqueness
    unique_captions = len({r["final_caption"] for r in rows})
    caption_uniqueness = unique_captions / n

    # Mean anchor quality
    mean_anchor_quality = mean(r["anchor_quality"] for r in rows)

    return {
        "n":                   n,
        "anchor_coverage":     anchor_coverage,
        "generic_rate":        generic_rate,
        "date_usage_rate":     date_usage_rate,
        "date_n":              len(date_rows),
        "place_usage_rate":    place_usage_rate,
        "gps_n":               len(gps_rows),
        "metadata_enriched":   metadata_enriched,
        "scene_detect_rate":   scene_detect_rate,
        "template_rate":       template_rate,
        "wc_min":              wc[0],
        "wc_p25":              wc_q[0],
        "wc_median":           wc_median,
        "wc_p75":              wc_q[2],
        "wc_max":              wc[-1],
        "wc_mean":             wc_mean,
        "caption_uniqueness":  caption_uniqueness,
        "unique_captions":     unique_captions,
        "mean_anchor_quality": mean_anchor_quality,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

_COL = 28   # label column width
_VAL = 7    # value column width


def fmt_pct(v: Optional[float], n: Optional[int] = None) -> str:
    if v is None:
        return "  n/a "
    base = f"{v:5.1f}%"
    return f"{base}  (n={n})" if n is not None else base


def print_metrics(m: dict, indent: str = "") -> None:
    i = indent
    print(f"{i}{'Images processed':<{_COL}}: {m['n']}")
    print()
    print(f"{i}--- Caption quality ---")
    print(f"{i}{'Anchor coverage':<{_COL}}: {fmt_pct(m['anchor_coverage'])}")
    print(f"{i}{'Generic rate':<{_COL}}: {fmt_pct(m['generic_rate'])}")
    print(f"{i}{'Template rate':<{_COL}}: {fmt_pct(m['template_rate'])}")
    print(f"{i}{'Caption uniqueness':<{_COL}}: {m['caption_uniqueness']:.2f}  ({m['unique_captions']} unique / {m['n']} total)")
    print(f"{i}{'Mean anchor quality':<{_COL}}: {m['mean_anchor_quality']:.2f}  (non-generic anchors / total)")
    print()
    print(f"{i}--- Metadata enrichment ---")
    print(f"{i}{'Metadata enriched rate':<{_COL}}: {fmt_pct(m['metadata_enriched'])}")
    print(f"{i}{'Date usage rate':<{_COL}}: {fmt_pct(m['date_usage_rate'], m['date_n'])}")
    print(f"{i}{'Place usage rate':<{_COL}}: {fmt_pct(m['place_usage_rate'], m['gps_n'])}")
    print()
    print(f"{i}--- Scene detection ---")
    print(f"{i}{'Scene detection rate':<{_COL}}: {fmt_pct(m['scene_detect_rate'])}")
    print()
    print(f"{i}--- Caption length (words) ---")
    print(f"{i}{'Min / P25 / Median':<{_COL}}: {m['wc_min']} / {m['wc_p25']:.0f} / {m['wc_median']:.0f}")
    print(f"{i}{'Mean / P75 / Max':<{_COL}}: {m['wc_mean']:.1f} / {m['wc_p75']:.0f} / {m['wc_max']}")


def print_caption_samples(rows: list[dict], n: int = 5) -> None:
    """Print the longest and shortest captions as a sanity-check sample."""
    by_wc = sorted(rows, key=lambda r: r["word_count"])
    print("\n  Shortest captions:")
    for r in by_wc[:n]:
        print(f"    [{r['album']}/{Path(r['image_path']).name}]  \"{r['final_caption']}\"")
    print("\n  Longest captions:")
    for r in reversed(by_wc[-n:]):
        print(f"    [{r['album']}/{Path(r['image_path']).name}]  \"{r['final_caption']}\"")


# ---------------------------------------------------------------------------
# Main evaluation runner
# ---------------------------------------------------------------------------


def evaluate(data_dir: str | Path, per_album: bool = True, samples: bool = True) -> dict:
    """
    Run the pipeline on every .jpg in data_dir and return a dict of results.

    Returns:
        {
            "overall": <metrics dict>,
            "per_album": {album_name: <metrics dict>, ...},
            "rows": [<per-image feature dict>, ...],
        }
    """
    data_dir = Path(data_dir)
    all_images = sorted(data_dir.glob("*/*.jpg"))
    if not all_images:
        print(f"No .jpg images found under {data_dir}")
        return {}

    print(f"Found {len(all_images)} images across "
          f"{len({p.parent for p in all_images})} albums.\n")

    metadata = load_metadata()
    rows: list[dict] = []

    for i, img_path in enumerate(all_images, 1):
        print(f"  [{i:>3}/{len(all_images)}] {img_path.parent.name}/{img_path.name}", end="\r")
        rows.append(extract(str(img_path), metadata))
    print()  # newline after the progress line

    overall = compute_metrics(rows)

    albums: dict[str, dict] = {}
    for album in sorted({r["album"] for r in rows}):
        albums[album] = compute_metrics([r for r in rows if r["album"] == album])

    # --- Print report ---
    print("\n" + "=" * 60)
    print("OVERALL METRICS")
    print("=" * 60)
    print_metrics(overall)

    if samples:
        print_caption_samples(rows)

    if per_album:
        print("\n" + "=" * 60)
        print("PER-ALBUM BREAKDOWN")
        print("=" * 60)
        for album, m in albums.items():
            print(f"\n  [{album}]")
            print_metrics(m, indent="  ")

    return {"overall": overall, "per_album": albums, "rows": rows}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the photo caption pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data_dir",
        default="/workspace/data",
        help="Root data directory containing one sub-folder per album.",
    )
    parser.add_argument(
        "--no_per_album",
        action="store_true",
        help="Skip the per-album breakdown.",
    )
    parser.add_argument(
        "--no_samples",
        action="store_true",
        help="Skip the shortest/longest caption samples.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        data_dir=args.data_dir,
        per_album=not args.no_per_album,
        samples=not args.no_samples,
    )
