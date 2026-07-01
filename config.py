"""
config.py
=========

Central configuration for the Aditya-L1 Solar Flare Detection Pipeline.
Only parameters that are currently used (or will be used immediately)
are included. No future placeholders.
"""

# ──────────────────────────────────────────────────────────────────────────────
# SXR (GOES-style, SoLEXS)
# ──────────────────────────────────────────────────────────────────────────────

# Rise detection
SXR_RISE_WINDOW_MIN = 3

# Base rise ratio (used if adaptive mode is disabled)
SXR_RISE_RATIO = 1.20

# Adaptive rise ratio
# Quiet Sun -> lower threshold to improve B-class detection
# Active Sun -> higher threshold to suppress false positives
SXR_BACKGROUND_SWITCH = 80.0

SXR_RISE_RATIO_QUIET = 1.15
SXR_RISE_RATIO_ACTIVE = 1.30

# New adaptive rise controls
SXR_MIN_POSITIVE_SLOPES = 0.70
SXR_MIN_RISE_RATE = 0.02
SXR_MIN_DURATION_SEC = 120

# Background estimation
SXR_BG_WINDOW_SEC = 1800
SXR_BG_PERCENTILE = 20
SXR_BG_RECOMPUTE_SEC = 300
SXR_BG_MIN_QUIET_SEC = 600

# Detection thresholds
SXR_MIN_FLUX_JUMP = 5.0
SXR_MIN_SNR = 3.0

# Event splitting
SXR_VALLEY_RATIO = 1.15

# Decay
SXR_DECAY_FRACTION = 0.50

# -----------------------------------------------------------------------------
# GOES detection algorithm parameters
# -----------------------------------------------------------------------------

# Moving average smoothing before flare detection
SXR_SMOOTH_WINDOW = 11

# Local extrema search windows
SXR_LOCAL_PEAK_WINDOW = 5
SXR_LOCAL_MIN_WINDOW = 5

# During decay, require a 25% rise from the valley before
# starting a new flare.
SXR_OVERLAP_RISE_RATIO = 1.25

# Minimum consecutive increasing samples
SXR_MIN_CONSECUTIVE_RISE = 4
# ──────────────────────────────────────────────────────────────────────────────
# HXR (HEL1OS)
# ──────────────────────────────────────────────────────────────────────────────

HXR_SIGMA_THRESHOLD = 2.0        # Default threshold

# Detector-specific thresholds
CDTE_SIGMA_THRESHOLD = 2.0
CZT_SIGMA_THRESHOLD = 2.5

HXR_SMOOTH_WINDOW_SEC = 5
HXR_BG_WINDOW_SEC = 1800
HXR_MIN_PERSISTENCE_SEC = 3

# ──────────────────────────────────────────────────────────────────────────────
# Peak / Multi-event handling
# ──────────────────────────────────────────────────────────────────────────────

PEAK_MERGE_WINDOW_SEC = 300

# ──────────────────────────────────────────────────────────────────────────────
# Merge layer
# ──────────────────────────────────────────────────────────────────────────────

MERGE_TIME_TOLERANCE_SEC = 120
MAX_PEAK_SEPARATION_SEC = 180
MAX_EVENT_GAP_SEC = 120

PREFLARE_MAX_LOOKBACK_SEC = 900

# ──────────────────────────────────────────────────────────────────────────────
# Quality / Instrument
# ──────────────────────────────────────────────────────────────────────────────

MIN_EVENT_SNR = 3.0
MIN_PEAK_PROMINENCE = 3.0

SDD_SATURATION_RUN_LENGTH = 5
CZT_BG_REGIME_MULTIPLIER = 3.0

# ──────────────────────────────────────────────────────────────────────────────
# GOES Calibration (placeholder until regression is fitted)
# ──────────────────────────────────────────────────────────────────────────────

GOES_CALIB_SLOPE = 1.0
GOES_CALIB_INTERCEPT = 0.0

# ──────────────────────────────────────────────────────────────────────────────
# Expected Columns
# ──────────────────────────────────────────────────────────────────────────────

SOLEXS_COLUMNS = ["TIME", "COUNTS"]

HEL1OS_COLUMNS = [
    "MJD",
    "ISOT",
    "CTR",
    "STAT_ERR",
]

HEL1OS_DETECTORS = [
    "cdte1",
    "cdte2",
    "czt1",
    "czt2",
]

# ──────────────────────────────────────────────────────────────────────────────
# Validation (GOES comparison)
# ──────────────────────────────────────────────────────────────────────────────

PEAK_MATCH_TOLERANCE_SEC = 120
START_MATCH_TOLERANCE_SEC = 180
END_MATCH_TOLERANCE_SEC = 300

# ──────────────────────────────────────────────────────────────────────────────
# GOES flare classes (Reference only)
# These are applied only after calibration to physical flux.
# Do NOT compare raw SoLEXS counts with these thresholds.
#
# A : <1e-7
# B : 1e-7 – 1e-6
# C : 1e-6 – 1e-5
# M : 1e-5 – 1e-4
# X : ≥1e-4
# ──────────────────────────────────────────────────────────────────────────────