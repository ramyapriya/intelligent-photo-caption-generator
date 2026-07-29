"""
Parse AWS Rekognition manifest files (.jpg.json) using regex.
These files use JSON-like syntax but without quoted keys (not strict JSON).
"""
import re
from pathlib import Path
from typing import List, Tuple

from config import REKOGNITION_CONFIDENCE_THRESHOLD, REKOGNITION_TOP_K


def parse_rekognition_labels(
    manifest_path: str,
    confidence_threshold: float = REKOGNITION_CONFIDENCE_THRESHOLD,
    top_k: int = REKOGNITION_TOP_K,
) -> Tuple[List[Tuple[str, float]], List[str]]:
    """
    Parse a Rekognition manifest file and return labels + anchors.

    Returns:
        labels_all: List of (name, confidence) sorted by confidence desc
        anchors:    Top-k label names with confidence >= threshold
    """
    text = Path(manifest_path).read_text(encoding="utf-8", errors="replace")

    # Extract all Name / Confidence pairs via regex
    names = re.findall(r'Name:\s*"?([A-Za-z0-9 _\-]+)"?', text)
    confs = re.findall(r'Confidence:\s*([0-9]+(?:\.[0-9]+)?)', text)

    # Pair them: Rekognition output pairs Name then Confidence per label block.
    # There may be extra Confidence values from BoundingBox Instances; we pair
    # by taking the first Confidence after each Name occurrence.
    labels_all: List[Tuple[str, float]] = []

    # Robust regex approach: find all Name/Confidence pairs in the text, then normalize and deduplicate.
    pattern = re.compile(
        r'Confidence:\s*([0-9]+(?:\.[0-9]+)?).*?Name:\s*"?([A-Za-z0-9 _\-]+)"?',
        re.DOTALL,
    )
    for m in pattern.finditer(text):
        conf_val = float(m.group(1))
        name_val = m.group(2).strip()
        # Normalize
        name_val = re.sub(r'\s+', ' ', name_val).lower()
        labels_all.append((name_val, conf_val))

    # Deduplicate by name, keeping the highest confidence for each label
    seen = {}
    for name, conf in labels_all:
        if name not in seen or conf > seen[name]:
            seen[name] = conf
    # Sort by confidence desc
    labels_all = sorted(seen.items(), key=lambda x: x[1], reverse=True)

    # Filter top-k by confidence threshold
    anchors = [name for name, conf in labels_all if conf >= confidence_threshold][:top_k]

    return labels_all, anchors


def load_anchors_for_image(image_path: str, **kwargs) -> List[str]:
    """
    Convenience: given an image path, load its manifest and return anchors.
    Returns empty list if manifest is missing.
    """
    manifest = image_path + ".json"
    if not Path(manifest).exists():
        return []
    _, anchors = parse_rekognition_labels(manifest, **kwargs)
    return anchors
