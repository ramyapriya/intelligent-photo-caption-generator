"""
Central configuration: all hard-coded constants for the caption pipeline.
"""
from __future__ import annotations

METADATA_JSON_PATH = "/workspace/data/metadata.json" # pre-extracted EXIF metadata for all images, keyed by absolute path
# ---------------------------------------------------------------------------
# BLIP caption model
# ---------------------------------------------------------------------------

BLIP_MODEL_ID = "Salesforce/blip-image-captioning-base"
IMAGE_MAX_LONG_EDGE = 512       # pixels; resize before inference to control speed
BLIP_MAX_NEW_TOKENS = 50        # maximum tokens BLIP may generate per image
BLIP_NO_REPEAT_NGRAM_SIZE = 3   # forbids any n-gram of this length from repeating
BLIP_REPETITION_PENALTY = 1.5   # >1.0 down-weights already-generated tokens

# ---------------------------------------------------------------------------
# AWS Rekognition manifest parsing
# ---------------------------------------------------------------------------

REKOGNITION_CONFIDENCE_THRESHOLD = 80.0    # minimum label confidence (%)
REKOGNITION_TOP_K = 6                      # labels to keep per image

# ---------------------------------------------------------------------------
# Pipeline aggregation
# ---------------------------------------------------------------------------

DOMINANT_ANCHORS_TOP_K = 3          # top cross-image anchors to carry forward
SHARED_ANCHOR_MIN_IMAGES = 2        # anchor must appear in >= this many images to be "strong"
CAPTION_SCENE_MIN_FREQ = 2          # scene must appear in >= this many captions to trigger template

# ---------------------------------------------------------------------------
# Caption post-processing
# ---------------------------------------------------------------------------

CAPTION_MIN_WORDS = 3               # captions shorter than this fall back to a template
CAPTION_MAX_WORDS = 15              # captions longer than this are truncated
CAPTION_MAX_FALLBACK_ANCHORS = 2    # max anchors used in the fallback "X and Y" title
DEFAULT_CAPTION = "Memories"        # returned when no images supplied / no usable content

# ---------------------------------------------------------------------------
# Label / anchor data
# ---------------------------------------------------------------------------

GENERIC_LABELS: set[str] = {
    "person", "people", "human", "man", "woman", "boy", "girl",
    "female", "male", "adult", "child", "kid", "outdoors", "outdoor",
    "nature", "accessories", "accessory", "apparel", "clothing",
    "vegetation", "plant", "building",
}

# Minimum keyword hits for an axis to be considered "confident".
# Axes below this score are ignored unless NO axis meets the threshold
# (in which case the strongest single-keyword match is still returned).
AXIS_MIN_SCORE = 2

# Axis-keyed scene rules: axis → scene → triggering keywords.
# Within each axis the scene with the most keyword hits wins (score-based).
# Axis priority for detect_scene(): social > activity > setting.
AXIS_RULES: dict[str, dict[str, set[str]]] = {
    "social": {
        "birthday": {"cake", "birthday", "party", "candle", "candles", "celebration",
                     "party hat", "dessert"},       # Rekognition uses "party hat" and "dessert" for birthday scenes
    },
    "activity": {
        "ski":     {"snow", "ski", "skiing", "snowboard", "mountain", "slope", "piste", "mountain range",
                    "helmet", "cable car", "gondola", "ski boot", "ski pole"},  # common Rekognition ski-resort labels
        "cooking": {"food", "meal", "kitchen", "cooking", "baking", "cookie", "bread", "cooktop"},
    },
    "setting": {
        "beach":  {"beach", "ocean", "sand", "coast", "sea", "shoreline", "surf", "vacation"},
        "garden": {"garden", "flower", "park", "grass", "lawn"},
        "nature": {"forest", "tree", "woods", "hiking", "trail", "fir", "abies"},
        "urban":  {"city", "street", "urban", "building", "architecture"},
        "water":  {"water", "lake", "river", "boat", "kayak", "canoe"},
        "home":   {"couch", "sofa", "furniture", "indoors", "cushion", "pillow",
                   "living room", "bedroom", "carpet"},  # indoor domestic photos
    },
}

# Anchor sets used for conditional template selection
SKI_MOUNTAIN_ANCHORS: set[str] = {"mountain", "slope", "ski", "skiing", "mountain range"}
BIRTHDAY_OUTDOOR_ANCHORS: set[str] = {"garden", "outdoor", "outdoors"}
GARDEN_FAMILY_ANCHORS: set[str] = {"family", "child", "kid", "people", "person"}

# ---------------------------------------------------------------------------
# Scene templates
# ---------------------------------------------------------------------------

SCENE_TEMPLATES: dict[str, str] = {
    "beach":            "Beach day",
    "ski_mountain":     "Ski day in the mountains",
    "ski_snow":         "Snowy mountain day",
    "birthday_garden":  "Birthday party in the garden",
    "birthday":         "Birthday party",
    "garden_family":    "Summer day in the garden",
    "garden":           "Garden day",
    "nature":           "Day in the forest",
    "water":            "Day on the water",
    "urban":            "City day",
    "cooking":          "Cooking together",
    "home":             "Family day at home",
}

# Phrases appended to a caption when a scene is detected but not reflected in the text
SCENE_GROUNDING_PHRASES: dict[str, str] = {
    "beach":    " at the beach",
    "ski":      " in the mountains",
    "birthday": " at a birthday party",
    "garden":   " in the garden",
    "cooking":  " in the kitchen",
    "nature":   " in the forest",
    "home":     " at home",
}

# Pseudo-anchors used to trigger the correct template when the scene comes from caption text
SCENE_PSEUDO_ANCHORS: dict[str, list[str]] = {
    "beach":    ["beach", "sand"],
    "ski":      ["ski", "mountain"],
    "birthday": ["birthday", "cake"],
    "garden":   ["garden", "flower"],
    "nature":   ["forest", "tree"],
    "water":    ["water", "lake"],
    "cooking":  ["food", "cookie"],
    "urban":    ["city", "building"],
    "home":     ["couch", "furniture"],
}
