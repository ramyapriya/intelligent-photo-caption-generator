"""
Main pipeline entry point.

Usage:
    generate_caption(image_paths: list[str]) -> str
"""
from __future__ import annotations

import logging
import time
from collections import Counter
from pathlib import Path
from typing import List, Tuple
import fire

logger = logging.getLogger(__name__)
from config import (
    CAPTION_SCENE_MIN_FREQ,
    DEFAULT_CAPTION,
    GENERIC_LABELS,
    SCENE_PSEUDO_ANCHORS,
    SHARED_ANCHOR_MIN_IMAGES,
)
from exif_features import (
    aggregate_date_anchor,
    get_datetime_for_image,
    load_metadata,
    meta_anchors_for_image,
)
from postprocess import clean_caption, compose_title, template_from_anchors, titleize
from caption_model import caption_image
from rekognition_parser import load_anchors_for_image
from utils import detect_scene, dominant_anchors


def process_image(
    image_path: str,
    meta_anchors: dict | None = None,
) -> Tuple[str, str, str, List[str]]:
    """
    Process a single image end-to-end: generate raw caption, extract anchors,
    and produce final caption.

    Args:
        image_path:   Absolute or relative path to a .jpg image.
        meta_anchors: Optional EXIF metadata dict {"date": ..., "place": ...}.
    Returns:
        A tuple of (image_path, raw_caption, final_caption, anchors).
    """
    t0 = time.perf_counter()
    raw = caption_image(image_path)
    t1 = time.perf_counter()

    anchors = load_anchors_for_image(image_path)
    t2 = time.perf_counter()

    final = titleize(raw, anchors, meta_anchors)
    t3 = time.perf_counter()

    logger.info(
        "[%s] captioning=%.3fs  anchors=%.3fs  postprocess=%.3fs  total=%.3fs",
        Path(image_path).name, t1 - t0, t2 - t1, t3 - t2, t3 - t0,
    )
    return image_path, raw, final, anchors


def consensus_place(image_metas: list[dict]) -> str | None:
    """
    Derive a single place string from per-image meta_anchors.

    Rules
    -----
    All images same city     → "{city}, {country}"
    Different cities, same country → "{country}"
    Different countries          → None  (drop location)
    """
    cities    = {m.get("city", "")    for m in image_metas}
    countries = {m.get("country", "") for m in image_metas}

    # Strip empties — images with no GPS shouldn't pollute consensus
    cities    = {c for c in cities    if c}
    countries = {c for c in countries if c}

    if not countries:
        return None

    if len(countries) > 1:
        return None  # different countries → drop location

    country = next(iter(countries))

    if len(cities) == 1:
        city = next(iter(cities))
        return f"{city}, {country}"

    # Multiple cities, same country → country only
    return country


def generate_caption(image_paths: List[str]) -> str:
    """
    Generate a single photobook-title caption for a page of 1–3 images.

    Args:
        image_paths: 1–3 absolute or relative paths to .jpg images.

    Returns:
        A short caption string (4–12 words, title-case), optionally enriched
        with date and location from EXIF metadata.
    """
    if not image_paths:
        return DEFAULT_CAPTION

    # Load metadata with absolute paths as keys for easy lookup during per-image processing.
    metadata = load_metadata()

    # Per-image meta_anchors (date + place from metadata + reverse geocoding)
    image_metas = [meta_anchors_for_image(p, metadata) for p in image_paths]

    # A tuple of (image_path, raw_caption, final_caption, anchors) for each image.
    results = [
        process_image(p, m) for p, m in zip(image_paths, image_metas)
    ]

    # Single image: caption already includes per-image EXIF date + place; return it
    if len(results) == 1:
        return results[0][2]

    # ------------------------------------------------------------------
    # Multi-image aggregation
    # ------------------------------------------------------------------

    # Identify dominant anchors across all images (for template selection and date/place enrichment).
    all_anchors = [r[3] for r in results]
    dominant = dominant_anchors(all_anchors)

    # Aggregate EXIF dates across all images
    datetimes = [get_datetime_for_image(p, metadata) for p in image_paths]
    agg_date  = aggregate_date_anchor(datetimes)

    # Aggregate place via consensus rules (spec §6.1)
    agg_place = consensus_place(image_metas)

    # Aggregate album signals (all images on a page share the same album)
    agg_season       = next((m.get("season")       for m in image_metas if m.get("season")),       None)
    agg_relationship = next((m.get("relationship") for m in image_metas if m.get("relationship")), None)
    album_anchors    = next((m.get("album_anchors") for m in image_metas if m.get("album_anchors")), [])

    agg_meta = {
        "date":         agg_date,
        "place":        agg_place,
        "season":       agg_season,
        "relationship": agg_relationship,
        "album_anchors": album_anchors,
    }

    # If a strong scene anchor appears in >= SHARED_ANCHOR_MIN_IMAGES images,
    # force a template (with aggregated date + place appended).
    # Album anchors count as shared across all images (user-provided ground truth).
    anchor_counts: Counter = Counter()
    for anchors in all_anchors:
        anchor_counts.update(set(anchors) | set(album_anchors))

    strong_shared = [
        a for a, c in anchor_counts.items()
        if c >= SHARED_ANCHOR_MIN_IMAGES and a.lower() not in GENERIC_LABELS
    ]
    if strong_shared and detect_scene(strong_shared):
        core = template_from_anchors(strong_shared + dominant, agg_meta)
        return compose_title(core, agg_meta)

    # Check if captions themselves share a scene
    caption_scenes = [detect_scene(clean_caption(r[1]).lower().split()) for r in results]
    scene_counts: Counter = Counter(s for s in caption_scenes if s)
    if scene_counts:
        dominant_caption_scene, freq = scene_counts.most_common(1)[0]
        if freq >= CAPTION_SCENE_MIN_FREQ or (freq == 1 and len(results) == 1):
            pseudo = SCENE_PSEUDO_ANCHORS.get(dominant_caption_scene, [dominant_caption_scene])
            core = template_from_anchors(pseudo + dominant, agg_meta)
            return compose_title(core, agg_meta)

    # Otherwise: pick the representative raw caption (longest clean caption)
    best = max(results, key=lambda r: len(clean_caption(r[1]).split()))
    return titleize(best[1], dominant, agg_meta)

if __name__ == "__main__":
    fire.Fire(generate_caption)
