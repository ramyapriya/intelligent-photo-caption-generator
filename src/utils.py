"""
Shared helpers used across the pipeline modules.
"""
from __future__ import annotations

from collections import Counter
from typing import List

from config import (
    AXIS_MIN_SCORE,
    AXIS_RULES,
    DOMINANT_ANCHORS_TOP_K,
    GENERIC_LABELS,
)

# Axis priority: social events are the strongest signal, then activities, then settings.
AXIS_PRIORITY = ("social", "activity", "setting")


# ---------------------------------------------------------------------------
# Scene and anchor helpers
# ---------------------------------------------------------------------------


def score(anchor_set: set[str], keywords: set[str]) -> int:
    """Count how many anchors match any keyword (prefix match)."""
    return sum(
        1 for word in anchor_set for kw in keywords
        if word == kw or word.startswith(kw)
    )


def detect_axes(anchors: List[str]) -> dict[str, str]:
    """
    Score anchors against AXIS_RULES; return the best-scoring scene per axis.

    Axes below AXIS_MIN_SCORE are excluded so that a single incidental keyword
    can't override strong evidence on another axis. If no axis meets the
    threshold the best single-match per axis is returned as a fallback (so a
    lone decisive label like "Birthday" is never silently dropped).
    """
    anchor_set = {a.lower() for a in anchors}
    all_scores: dict[str, tuple[str, int]] = {}
    for axis, scenes in AXIS_RULES.items():
        best_scene, best_score = None, 0
        for scene, keywords in scenes.items():
            s = score(anchor_set, keywords)
            if s > best_score:
                best_score, best_scene = s, scene
        if best_scene:
            all_scores[axis] = (best_scene, best_score)

    confident = {ax: sc for ax, (sc, s) in all_scores.items() if s >= AXIS_MIN_SCORE}
    if confident:
        return confident
    # Fallback: return whatever weak signal exists (preserves single-label behaviour)
    return {ax: sc for ax, (sc, _) in all_scores.items()}


def detect_scene(anchors: List[str]) -> str | None:
    """
    Map anchors to a broad scene category string (backward-compatible).
    Uses score-based detection via detect_axes(); returns the scene from the
    highest-priority axis that has evidence.
    """
    axes = detect_axes(anchors)
    for axis in AXIS_PRIORITY:
        if axis in axes:
            return axes[axis]
    return None


def meaningful_anchors(anchors: List[str]) -> List[str]:
    """Filter out generic/uninformative labels."""
    return [a for a in anchors if a.lower() not in GENERIC_LABELS]


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------

def dominant_anchors(all_anchors: List[List[str]], top_k: int = DOMINANT_ANCHORS_TOP_K) -> List[str]:
    """Count anchors across all images; return the top_k most frequent ones."""
    counter: Counter = Counter()
    for anchors in all_anchors:
        counter.update(anchors)
    return [name for name, _ in counter.most_common(top_k)]
