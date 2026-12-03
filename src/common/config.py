"""
Central configuration for LPCVC 2026 Track 1.

All data paths, QAI Hub settings, output directories, and CLIP constants
live here. Import from any script instead of hardcoding values inline.

Paths support environment variable overrides — no code edits needed
when running on a different machine:

    set LPCVC_DATA_DIR=D:\\datasets\\lpcvc_sample
    set LPCVC_COCO_DIR=D:\\datasets\\coco
    set QAI_HUB_IMAGE_DATASET=d_new_upload_id
    python src/local/inference_pytorch.py

On Linux/Mac use export instead of set:
    export LPCVC_DATA_DIR=/data/lpcvc_sample
"""

import os

# ── Sample dataset (competition data) ────────────────────────────────────────
# LPCVC_DATA_DIR wins if set. Otherwise probe the known checkout locations and
# take the first that exists, so no invocation needs an env-var prefix on a
# machine where the data sits in one of them.
_SAMPLE_DATA_CANDIDATES = [
    "/data/datasets/lpcvc_track1_sample_data",              # rama-forge laptop
    "/mnt/rama_ml/data/lpcvc_track1_sample_data",
    "/mnt/sandbox/ryara/datasets/lpcvc_track1_sample_data",
    r"C:\rama\projects\data\lpcvc_track1_sample_data",
]


def _first_existing(candidates, fallback):
    for c in candidates:
        if os.path.isdir(c):
            return c
    return fallback


SAMPLE_DATA_DIR = os.environ.get("LPCVC_DATA_DIR") or _first_existing(
    _SAMPLE_DATA_CANDIDATES, _SAMPLE_DATA_CANDIDATES[0]
)
IMAGE_DIR = os.path.join(SAMPLE_DATA_DIR, "images")
IMG_LIST  = os.path.join(SAMPLE_DATA_DIR, "img_list.csv")
TXT_LIST  = os.path.join(SAMPLE_DATA_DIR, "txt_list.csv")

# ── Training datasets ─────────────────────────────────────────────────────────
# Same rule as the sample dataset: env var wins, else first location that exists.
_COCO_CANDIDATES = [
    "/data/datasets/coco",                                   # rama-forge laptop
    "/mnt/rama_ml/data/coco",
    "/mnt/sandbox/ryara/datasets/coco",                      # GPU server
    r"C:\rama\projects\data\coco",
]
_FLICKR30K_CANDIDATES = [
    "/data/datasets/flickr30k",
    "/mnt/rama_ml/data/flickr30k",
    "/mnt/sandbox/ryara/datasets/flickr30k",
    r"C:\rama\projects\data\flickr30k",
]
COCO_DATA_DIR = os.environ.get("LPCVC_COCO_DIR") or _first_existing(
    _COCO_CANDIDATES, _COCO_CANDIDATES[0]
)
FLICKR30K_DIR = os.environ.get("LPCVC_FLICKR30K_DIR") or _first_existing(
    _FLICKR30K_CANDIDATES, _FLICKR30K_CANDIDATES[0]
)

COCO_JSON         = os.path.join(COCO_DATA_DIR, "dataset_coco.json")
FLICKR30K_JSON    = os.path.join(FLICKR30K_DIR, "dataset_flickr30k.json")
FLICKR30K_IMG_DIR = os.path.join(FLICKR30K_DIR, "images")

# ── Output directories ────────────────────────────────────────────────────────
# Default to paths relative to this file's repo root so the code works on any
# machine (Windows, Linux GPU server) without code edits.  Override via env
# vars when a different storage location is needed (e.g. /mnt/artifacts/...).
# to override use something like: 
# export LPCVC_ONNX_DIR=/mnt/artifacts/ryara/lpcvc/exported_onnx 
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ONNX_DIR        = os.environ.get("LPCVC_ONNX_DIR",         os.path.join(_REPO_ROOT, "exported_onnx"))
PROFILE_LOG_DIR = os.environ.get("LPCVC_PROFILE_LOG_DIR",  os.path.join(_REPO_ROOT, "profile_logs"))
DIAGNOSTICS_DIR = os.environ.get("LPCVC_DIAGNOSTICS_DIR",  os.path.join(_REPO_ROOT, "diagnostics"))
CHECKPOINTS_DIR = os.environ.get("LPCVC_CHECKPOINTS_DIR",  os.path.join(_REPO_ROOT, "lora_checkpoints"))

# ── QAI Hub ───────────────────────────────────────────────────────────────────
# Target device. Switched from "XR2 Gen 2 (Proxy)" to the Galaxy S22 family:
# Snapdragon 8 Gen 1 / sm8450, Hexagon v69 — the same HTP generation the AIMET
# htp_v69 quantsim config targets. Override with QAI_HUB_DEVICE or --device.
DEVICE_NAME              = os.environ.get("QAI_HUB_DEVICE",         "Samsung Galaxy S22 (Family)")
DEFAULT_IMAGE_DATASET_ID = os.environ.get("QAI_HUB_IMAGE_DATASET",  "d7mgrjpl7")  # uploaded 2026-12-03
DEFAULT_TEXT_DATASET_ID  = os.environ.get("QAI_HUB_TEXT_DATASET",   "d9ke4jdd9")  # uploaded 2026-12-03

# ── Calibration data (for compile-time INT8 quantization) ────────────────────
# Override via env vars or CLI --calib-source / --calib-samples
CALIBRATION_SOURCE    = os.environ.get("LPCVC_CALIB_SOURCE",    "coco")  # sample | coco | flickr30k
CALIBRATION_N_SAMPLES = int(os.environ.get("LPCVC_CALIB_N_SAMPLES", "500"))

# ── Competition constraints ───────────────────────────────────────────────────
# Hard threshold: image + text encoder combined. Recall@10 is only scored if the
# submission comes in under this.
LATENCY_BUDGET_MS = float(os.environ.get("LPCVC_LATENCY_BUDGET_MS", "35"))

# ── CLIP model ────────────────────────────────────────────────────────────────
CLIP_MEAN     = (0.48145466, 0.4578275,  0.40821073)
CLIP_STD      = (0.26862954, 0.26130258, 0.27577711)
SLUG_TO_MODEL = {"": "ViT-B/16", "_vitl14": "ViT-L/14"}


# ── Helpers ───────────────────────────────────────────────────────────────────
def ensure_output_dirs():
    """Create all standard output directories if they don't exist.

    Call once at the top of any script that reads/writes output folders.
    Safe to call multiple times (exist_ok=True).
    """
    for d in [ONNX_DIR, PROFILE_LOG_DIR, DIAGNOSTICS_DIR, CHECKPOINTS_DIR]:
        os.makedirs(d, exist_ok=True)
