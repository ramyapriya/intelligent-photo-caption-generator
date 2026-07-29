"""
Post-processing: fuse raw BLIP caption + Rekognition anchors + EXIF metadata
into a short photobook-title caption.
"""
from __future__ import annotations

import re
from typing import List, Optional

from config import (
    BIRTHDAY_OUTDOOR_ANCHORS,
    CAPTION_MAX_FALLBACK_ANCHORS,
    CAPTION_MAX_WORDS,
    CAPTION_MIN_WORDS,
    DEFAULT_CAPTION,
    GARDEN_FAMILY_ANCHORS,
    SCENE_GROUNDING_PHRASES,
    SCENE_TEMPLATES,
    SKI_MOUNTAIN_ANCHORS,
)
from utils import detect_scene, meaningful_anchors

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BOILERPLATE = re.compile(
    r"^\s*(a\s+)?(photo|picture|image|photograph)\s+of\s+",
    re.IGNORECASE,
)
LEADING_PHRASES = re.compile(
    r"^\s*(there\s+is|this\s+is|here\s+is|i\s+see)\s+",
    re.IGNORECASE,
)
FILLER_VERBS = re.compile(
    r"\b(standing|sitting|posing|looking|smiling|wearing|walking)\b",
    re.IGNORECASE,
)
ORPHAN_AUX = re.compile(
    r"\b(is|are|was|were)\s+(?=\b(while|as|who|that|and|in|on|at|with|to)\b|$)",
    re.IGNORECASE,
)
GENERIC_ONLY = re.compile(
    r"^\s*(a\s+)?(person|people|man|woman|group|outdoor|outdoors|nature)\s*$",
    re.IGNORECASE,
)
TRAILING_PREP = re.compile(
    r"\s+\b(in|on|at|of|with|to|from|for|by|the|a|an)\b\s*$",
    re.IGNORECASE,
)
TRAILING_PARTICIPLE = re.compile(
    r"\s+\b\w+(?:ed|ing)\b\s*$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# A) clean_caption
# ---------------------------------------------------------------------------


def clean_caption(raw: str) -> str:
    text = raw.strip()
    text = BOILERPLATE.sub("", text)
    text = LEADING_PHRASES.sub("", text)
    text = FILLER_VERBS.sub("", text)
    text = ORPHAN_AUX.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.rstrip(".,!?;:")
    for _ in range(3):
        new = TRAILING_PREP.sub("", text).strip()
        if new == text:
            break
        text = new
    return text


# ---------------------------------------------------------------------------
# B) contains_anchor
# ---------------------------------------------------------------------------


def contains_anchor(text: str, anchors: List[str]) -> List[str]:
    """Return subset of anchors whose words appear in text."""
    text_lower = text.lower()
    found = []
    for anchor in anchors:
        if anchor.lower() in text_lower:
            found.append(anchor)
    return found


# ---------------------------------------------------------------------------
# C) template_from_anchors
# ---------------------------------------------------------------------------


def template_from_anchors(anchors: List[str], meta: Optional[dict] = None) -> str:
    """Generate a short title from anchors when raw caption is unusable."""
    anchor_set = {a.lower() for a in anchors}
    scene = detect_scene(anchors)

    if scene == "beach":
        return SCENE_TEMPLATES["beach"]
    if scene == "ski":
        key = "ski_mountain" if SKI_MOUNTAIN_ANCHORS & anchor_set else "ski_snow"
        return SCENE_TEMPLATES[key]
    if scene == "birthday":
        key = "birthday_garden" if BIRTHDAY_OUTDOOR_ANCHORS & anchor_set else "birthday"
        return SCENE_TEMPLATES[key]
    if scene == "garden":
        key = "garden_family" if GARDEN_FAMILY_ANCHORS & anchor_set else "garden"
        return SCENE_TEMPLATES[key]
    if scene in SCENE_TEMPLATES:
        return SCENE_TEMPLATES[scene]

    # No vision scene — fall back to album-derived relationship + season signals
    if meta:
        season = meta.get("season")
        relationship = meta.get("relationship")
        if season and relationship:
            return f"{season} with {relationship.title()}"
        if relationship:
            return f"With {relationship.title()}"
        if season:
            return f"{season} Day"

    # Fallback: use top meaningful anchors
    useful = meaningful_anchors(anchors)
    if not useful:
        return DEFAULT_CAPTION
    nice = [a.title() for a in useful[:CAPTION_MAX_FALLBACK_ANCHORS]]
    if len(nice) == 2:
        return f"{nice[0]} and {nice[1]}"
    return f"{nice[0]} day"


# ---------------------------------------------------------------------------
# D) compose_title
# ---------------------------------------------------------------------------


def compose_title(core: str, meta: Optional[dict]) -> str:
    """
    Append date / place metadata to a core caption string.

    Rules (spec §D.3)
    -----------------
    place + date  → "{core} in {place}, {month_year}"
    date only     → "{date} — {core}"
    place only    → "{core} in {place}"
    neither       → core
    """
    if not meta:
        return core
    date  = meta.get("date")
    place = meta.get("place")

    if place and date:
        # Use month-year for readability when place is present
        parts = date.split()
        month_year = " ".join(parts[-2:]) if len(parts) >= 2 else date
        candidate = f"{core} in {place}, {month_year}"
        if len(candidate) <= 80:
            return candidate
        # Place makes it too long — fall back to date-only
        candidate = f"{date} — {core}"
        return candidate if len(candidate) <= 80 else core

    if date:
        candidate = f"{date} — {core}"
        return candidate if len(candidate) <= 80 else core

    if place:
        candidate = f"{core} in {place}"
        return candidate if len(candidate) <= 80 else core

    return core


# ---------------------------------------------------------------------------
# E) titleize  (main entry point)
# ---------------------------------------------------------------------------


def titleize(
    raw_caption: str,
    anchors: List[str],
    meta_anchors: Optional[dict] = None,
) -> str:
    """
    Produce a short photobook-title caption from a raw ML caption + anchors
    and optional EXIF metadata.
    """
    meta_anchors = meta_anchors or {}

    # Merge album-derived scene words into the anchor pool (lower priority than Rekognition)
    album_anchors = meta_anchors.get("album_anchors", [])
    rekognition_lower = {a.lower() for a in anchors}
    effective_anchors = anchors + [a for a in album_anchors if a not in rekognition_lower]

    clean = clean_caption(raw_caption)

    # Too generic / too short → use template (still apply meta)
    if len(clean.split()) < CAPTION_MIN_WORDS or GENERIC_ONLY.match(clean):
        return compose_title(template_from_anchors(effective_anchors, meta_anchors), meta_anchors)

    # Truncate to max words, then re-strip dangling prepositions/participles
    words = clean.split()
    if len(words) > CAPTION_MAX_WORDS:
        clean = " ".join(words[:CAPTION_MAX_WORDS])
        for _ in range(4):
            prev = clean
            clean = TRAILING_PREP.sub("", clean).strip()
            clean = TRAILING_PARTICIPLE.sub("", clean).strip()
            if clean == prev:
                break

    # Only append grounding if the scene isn't already clear from the caption
    useful = meaningful_anchors(effective_anchors)
    found = contains_anchor(clean, useful) if useful else []
    scene = detect_scene(effective_anchors)
    caption_scene = detect_scene(clean.lower().split())

    if not found and useful and scene and not caption_scene:
        phrase = SCENE_GROUNDING_PHRASES.get(scene)
        if phrase:
            clean = clean + phrase

    return compose_title(clean.title(), meta_anchors)
