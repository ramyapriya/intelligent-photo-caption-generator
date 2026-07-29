# Photo Caption Pipeline

An image captioning pipeline that generates short, photobook-title style captions for individual photos or a page of 1–3 photos. The pipeline combines a Hugging Face BLIP captioning model, AWS Rekognition scene labels, and EXIF metadata (timestamp + GPS → reverse geocoding) to produce grounded, concise titles
---

Note: You can find a detailed write-up of this project [here](https://app.notion.com/p/Write-up-30e0db337fef8076b89eec4300c5b9d8)

## Setup

### Using Docker (recommended)

```bash
# Build the image
docker build -t caption-pipeline .

# Run interactively with your data mounted
docker run -it caption-pipeline bash
```

---

## Repository Structure

```
.
├── src/
│   ├── __init__.py
│   ├── config.py              # All constants and tunable parameters
│   ├── caption_model.py       # BLIP model wrapper (HuggingFace)
│   ├── rekognition_parser.py  # AWS Rekognition manifest file parser
│   ├── exif_features.py       # EXIF metadata loader: date, GPS, album name parsing
│   ├── reverse_geocode.py     # Offline reverse geocoding (lat/lon → city, country)
│   ├── build_image_df.py      # Builds a DataFrame of images with EXIF columns
│   ├── postprocess.py         # Caption cleaning, fusion, and templating
│   ├── utils.py               # Shared helpers (scene detection, aggregation)
│   ├── pipeline.py            # Public API: generate_caption(); CLI entry point
│   └── evaluate.py            # Evaluation script: metrics across all images
├── notebooks/
│   ├── 01_exploration.ipynb   # Dataset exploration and label statistics
│   ├── 02_caption_pipeline.ipynb  # End-to-end pipeline runs and evaluation
│   └── eda.ipynb              # Additional exploratory data analysis
├── requirements.txt
└── Dockerfile
```

---

## High-Level Overview

The pipeline exposes a single function:

```python
from src.pipeline import generate_caption

caption = generate_caption(["path/to/image1.jpg", "path/to/image2.jpg"])
# → "Birthday Party In The Garden in Brighton, UK, July 2023"
```

It accepts 1–3 image paths and returns one short, title-cased string.

You can either run the script

```bash
python src/pipeline.py image1.jpg image2.jpg image3.jpg
```

(OR)

To run the end-to-end pipeline and explore results visually (per-image caption table, image grids, multi-image page captions, and evaluation metrics), run the `02_caption_pipeline.ipynb` notebook.

### How it works

Each image is processed through four stages:

1. **VLM caption** — BLIP generates a free-text description of the image (e.g., `"a group of people sitting in a garden with a birthday cake"`).
2. **Rekognition anchors** — A `.jpg.json` manifest file (pre-computed AWS Rekognition output) is parsed to extract high-confidence scene labels (e.g., `["garden", "birthday cake", "party"]`).
3. **EXIF metadata** — The timestamp is read and formatted as a date anchor (e.g., `"14 September 2018"`). If GPS coordinates are present, they are reverse-geocoded offline to a coarse city + country (e.g., `"Bondi Beach, Australia"`). The album directory name is also parsed for season, relationship, and scene keywords.
4. **Post-processing / fusion** — The raw caption and anchors are fused into a short title by cleaning boilerplate, detecting the dominant scene, and either refining the BLIP caption or falling back to a scene template. Date and place are appended if available via `compose_title()`.

For multi-image pages, a fifth **aggregation** step counts anchors across all images, identifies strong shared themes, derives a consensus place (same city → city; same country → country; mixed → drop), aggregates dates into a range, and selects or generates a single representative caption for the page.

---

## Design Choices and Thought Process

### Why a hybrid (VLM + symbolic) approach?

BLIP alone produces fluent sentences but often defaults to generic phrasing ("a group of people standing outdoors"). Rekognition labels are highly accurate for scene/object identification but lack the grammar to form readable titles. Combining both gives:

- **Grounding**: Rekognition labels constrain what the caption can talk about.
- **Fluency**: BLIP output, once cleaned, reads naturally.
- **Resilience**: When either signal is weak, the other compensates.

This was chosen over alternatives such as:
- _Pure BLIP_: Too often produces long, generic captions unsuitable as titles.
- _Pure template/label_: Produces rigid output with no linguistic variety.
- _Larger VLMs (GPT-4V, LLaVA)_: More powerful but slower, costlier, and harder to deploy on-device.

### Model selection: `Salesforce/blip-image-captioning-base`

BLIP-base is fast enough to run on CPU (aided by resizing images to a 512 px long edge), widely available via HuggingFace, and produces clean single-sentence captions that are easy to post-process. The model is loaded lazily and cached in-process so repeated calls are cheap.

### Scene-rule templating

Rather than training a classifier, scene detection uses an axis-keyed lookup table ([`AXIS_RULES` in config.py](src/config.py#L58)): axes are evaluated in priority order (`social > activity > setting`), and within each axis the scene with the most keyword hits wins. When a scene is detected and the BLIP caption is too generic, a pre-defined template is returned (e.g., `"Ski Day In The Mountains"`). This is intentional:

- Interpretable and easy to edit without retraining.
- Consistent output quality for the most common photo categories.
- Templates can be A/B tested independently of the ML model.

### Reverse geocoding — privacy-first, offline

GPS coordinates are reverse-geocoded using the [`reverse_geocoder`](https://github.com/thampiman/reverse-geocoder) offline library — no external API calls and no raw coordinate leakage ([`src/reverse_geocode.py`](src/reverse_geocode.py)). Coordinates are rounded to 2 decimal places (~1 km grid) before lookup and caching, keeping output at city/country granularity. Results are persisted to a local JSON cache (`data/geocode_cache.json`) so each unique grid cell is only looked up once.

For multi-image pages, a `consensus_place()` rule applies: all same city → include city + country; different cities but same country → country only; different countries → drop location.

### Album name parsing

The album directory name (e.g., `summer-beach-family`) is parsed into structured signals: season (`Summer`), relationship (`family`), and residual scene keywords (`beach`). These are merged into the anchor pool as lower-priority hints, allowing album metadata to serve as a tiebreaker when vision and Rekognition signals are weak.

### All thresholds in one place

Every magic number lives in [`src/config.py`](src/config.py), including confidence thresholds, word-count limits, and top-K values. This makes tuning straightforward and avoids scattered constants.

### Post-processing rules

`clean_caption()` in [`src/postprocess.py`](src/postprocess.py) removes:
- Boilerplate prefixes: `"a photo of"`, `"an image of"`, `"there is"`, etc.
- Filler verbs: `standing`, `sitting`, `posing`, `looking`, `smiling`.
- Orphaned auxiliaries and trailing prepositions left behind by the above removals.
- Captions exceeding `CAPTION_MAX_WORDS` (15) are truncated cleanly.

If the cleaned caption is shorter than `CAPTION_MIN_WORDS` (3) or matches a generic-only pattern, the pipeline falls back to `template_from_anchors()`.

`compose_title()` appends date and place to the core caption following a fixed precedence:
- place + date → `"{core} in {place}, {month_year}"`
- date only → `"{date} — {core}"`
- place only → `"{core} in {place}"`
- neither → core unchanged

Output is capped at 80 characters; if the enriched form would exceed that, the least-informative suffix is dropped.

---

## Implementation Path

### High-level framework

```
image_paths (1–3)
       │
       ├─── BLIP model ──────────────────────► raw_caption
       │     (HuggingFace blip-base)
       │
       ├─── Rekognition manifest parser ──────► anchors [ label, label, … ]
       │     (.jpg.json, ≥80 % conf, top-6)
       │
       └─── EXIF / album metadata ────────────► date, place (reverse-geocoded)
             (pre-extracted metadata.json)               │
                                                         ▼
                                             ┌───────────────────────┐
                                             │  Post-processing /    │
                                             │  Fusion               │
                                             │  clean_caption()      │
                                             │  detect_scene()       │
                                             │  template_from_anchors│
                                             │  compose_title()      │
                                             └───────────┬───────────┘
                                                         │
                    ┌────────────────────────────────────┤
                    │  Multi-image only                  │
                    │  aggregate anchors + dates + place │
                    │  consensus_place()                 │
                    └────────────────────────────────────┘
                                                         │
                                                         ▼
                                               final_caption (str)
```

---

## Assumptions

- **Manifest files always exist** alongside the image as `<image>.json` (e.g., `Image_1.jpg` → `Image_1.jpg.json`). The parser returns an empty list gracefully if the manifest is missing.
- **Images are JPEG files**. Pillow can handle other formats, but the manifest convention assumes `.jpg`.
- **EXIF metadata is pre-extracted** into `data/metadata.json` (keyed by absolute image path) rather than read from each file at inference time, to avoid re-opening images unnecessarily.
- **1–3 images per page**. The aggregation logic is designed for this range and may degrade beyond this limit but is untested for now.

---

## Input / Output Examples

**Pipeline flow from input image -> final output caption**

### Single image — beach scene (`data/day-at-beach/Image_3.jpg`)

**Manifest labels** (`Image_3.jpg.json`) — all labels returned by Rekognition, with those passing the ≥80% threshold marked:

| Label | Confidence | Passes threshold? |
|---|---|---|
| Person | 99.74 | ✓ |
| Human | 99.74 | ✓ |
| Doctor | 97.76 | ✓ |
| Mammal | 93.71 | ✓ |
| Pet | 93.71 | ✓ |
| Dog | 93.71 | ✓ (top-6 cutoff) |
| Canine | 93.71 | dropped (top-6 exceeded) |
| Animal | 93.71 | dropped |
| Veterinarian | 92.03 | dropped |
| People | 66.61 | ✗ below threshold |

> Note: `Beach`, `Ocean`, and `Sand` are **absent** from this manifest entirely. Rekognition detected a dog/canine scene, not a beach scene — the beach is visible to BLIP but wasn't labelled with enough confidence to survive the threshold filter.

**Anchors passed to pipeline:** `["person", "human", "doctor", "mammal", "pet", "dog"]`

**Intermediate values:**
```
raw_caption   : "a man and woman sitting on the beach with their dog"
clean_caption : "a man and woman on the beach with their dog" (filler verb "sitting" stripped)
detected scene (from anchors): None; no beach/water keywords in anchors
meaningful_anchors: ["doctor", "mammal", "pet", "dog"]
contains_anchor(clean, meaningful): ["dog"]; dog found in caption → no grounding phrase appended
```

**Output:** `"A Man And Woman On The Beach With Their Dog"`

> The pipeline reaches the correct result entirely via BLIP — the model sees the beach even though Rekognition didn't label it above the confidence threshold. The `dog` anchor is confirmed by the caption, so no template override fires.

---

### Single image — ski holiday

**Inputs:**
- `Image_7.jpg` — a skier on a snowy mountain slope
- `Image_7.jpg.json` manifest containing labels: `Snow (99.1)`, `Ski (96.2)`, `Mountain (93.5)`, `Slope (88.7)`, `Outdoors (82.1)`
- EXIF: datetime `2023-03-14`, GPS → `Chamonix, France`

**Intermediate values:**
```
raw_caption  : "a person skiing down a snow covered mountain"
clean_caption: "a person down a snow covered mountain"  (filler verb "skiing" removed)
detected scene: ski
do anchors contain SKI_MOUNTAIN_ANCHORS?: True
core: "Ski Day In The Mountains"
meta: {date: "14 March 2023", place: "Chamonix, France"}
```

**Output:** `"Ski Day In The Mountains in Chamonix, France, March 2023"`

---

### Single image — birthday party

**Inputs:**
- `Image_2.jpg` — people around a birthday cake in a garden
- `Image_2.jpg.json` manifest containing labels: `Birthday Cake (98.3)`, `Party (94.6)`, `Garden (90.1)`, `People (87.4)`

**Intermediate values:**
```
raw_caption  : "a group of people standing around a birthday cake in a garden"
clean_caption: "a group of people around a birthday cake in a garden"
detected scene: birthday
BIRTHDAY_OUTDOOR_ANCHORS match: {"garden"}  → True
```

**Output:** `"Birthday Party In The Garden"`

---

### Multi-image page — shared beach scene

**Inputs:** 3 beach photos, each with manifest labels including `beach`, `ocean`, or `sand`

**Aggregation:**
```
anchor_counts: {"beach": 3, "ocean": 2, "sand": 2, "outdoors": 3, "person": 3}
strong_shared (non-generic, ≥ 2 images): ["beach", "ocean", "sand"]
detected scene from strong_shared: beach
→ force template
consensus_place: "Bondi Beach, Australia"  (all images same GPS grid cell)
agg_date: "January 2024"  (all same month)
```

**Output:** `"Beach Day in Bondi Beach, Australia, January 2024"`

---

### Multi-image page — mixed content (no strong shared anchor)

**Inputs:** 3 images from a garden party — one with cake, one with flowers, one with family

**Aggregation:**
```
strong_shared: []  (no single anchor appears in ≥ 2 images)
caption_scenes: ["birthday", None, "garden"]  (only 1 scene from captions)
→ fall back to best raw caption
best raw: "children playing in the garden with a birthday cake"
clean:    "children in the garden with a birthday cake"
dominant: ["garden", "cake", "children"]
```

**Output:** `"Children In The Garden With A Birthday Cake"`

---

### Fallback — no anchors, generic caption

**Inputs:** Image with empty manifest; BLIP returns `"a person outdoors"`

**Intermediate values:**
```
clean_caption: "a person outdoors"
GENERIC_ONLY match: True
anchors: []
meaningful_anchors: []
```

**Output:** `"Memories"` (default)

---

## Evaluation Approach

Because there is no ground-truth dataset of "correct" captions, evaluation uses two proxy strategies (see [`notebooks/02_caption_pipeline.ipynb`](notebooks/02_caption_pipeline.ipynb)):

1. **Anchor coverage** — percentage of final captions that contain at least one of the image's top-5 Rekognition anchors (or a synonym). Higher is better; a low score indicates the caption is generic or hallucinated.

2. **Generic rate** — percentage of final captions that match only generic patterns (`"Memories"`, `"Person Day"`, etc.). Lower is better.

3. **Metadata usage rate** — percentage of captions that include date / place when EXIF data is present. Higher is better.

4. **Qualitative grid** — a table of ~20 images showing top anchors, raw caption, and final caption, reviewed manually for correctness and naturalness.

---

## Production & Privacy Notes

- **On-device deployment**: BLIP-base can be quantised (e.g., INT8 via `bitsandbytes`) and bundled in the mobile app, removing any external network call for captioning. Rekognition manifest generation can be replaced with a lightweight on-device scene classifier (e.g., MobileNetV3 fine-tuned on common photo categories).
- **In-house inference**: Both BLIP inference and label extraction can run inside a VPC with no photos leaving controlled infrastructure.
- **Reverse geocoding privacy**: The offline `reverse_geocoder` library means GPS coordinates never leave the device. Coordinates are rounded to ~1 km before lookup; the cache stores only rounded keys and city/country strings — no raw coordinates are persisted.
- **Observability**: Key metrics to monitor — caption latency (p50/p95), `generic_rate`, `metadata_usage_rate`, model error rate, and, user edit rate on captions.

---

## TODOs

### Phase 2 — Quality & features

- [ ] Add synonym mapping in `contains_anchor()` so "sea" matches a caption containing "ocean"
- [ ] Handle multi-word Rekognition labels (e.g., `"Mountain Range"`) more robustly in `detect_scene()`
- [ ] Improve `GENERIC_ONLY` pattern — currently misses phrases like `"two people outdoors"`
- [ ] Tune `CAPTION_MIN_WORDS` threshold; some short captions (e.g., `"ski slope"`) are actually good
- [ ] Support >3 images per page with better anchor frequency weighting
- [ ] Add a `confidence` score to the output so callers can decide whether to show or hide the caption
- [ ] Add unit tests for `clean_caption`, `template_from_anchors`, and `titleize` with edge cases
- [ ] Add integration test that runs `generate_caption` on a fixture image without requiring the BLIP model (mock `caption_image`)
- [ ] Replace global lazy-load model state in `caption_model.py` with a proper singleton / dependency-injected class

### Phase 3 — Production readiness

- [ ] Structured logging (JSON) with `image_path`, `scene`, `caption`, `latency_ms` per request
- [ ] Expose `generate_caption` as a FastAPI endpoint with input validation
- [ ] Add model version pinning and a hash check on the BLIP model weights
- [ ] Evaluate quantised BLIP variants (INT8, ONNX) for on-device deployment
- [ ] Design a lightweight online scene classifier to replace Rekognition manifests in production
- [ ] Benchmark latency per image on CPU and document hardware requirements
