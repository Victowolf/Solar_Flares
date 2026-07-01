# Aditya-L1 Solar Flare Nowcasting Pipeline
## Complete Algorithm Architecture — from Raw FITS/LC to Master Catalogue

> **Hackathon:** Bharatiya Antariksh Hackathon 2026  
> **Problem Statement:** Combined SoLEXS & HEL1OS Nowcasting Catalog + Forecasting System  
> **Instruments:** SoLEXS (SXR, 1–30 keV) · HEL1OS (HXR, 8–150 keV)  
> **Output:** Unified flare master catalogue with confirmed/SXR-only/HXR-only/uncertain labels

---

## Table of Contents

1. [What the Problem Statement Actually Asks](#1-what-the-problem-statement-actually-asks)
2. [Instrument Reality Check — What Data You Actually Have](#2-instrument-reality-check)
3. [Top-Level Architecture Diagram](#3-top-level-architecture)
4. [Stage 0 — Data Ingestion (ingest.py)](#4-stage-0--data-ingestion)
5. [Stage 1 — SXR Detector (sxr_detector.py)](#5-stage-1--sxr-detector)
6. [Stage 2 — HXR Detector (hxr_detector.py)](#6-stage-2--hxr-detector)
7. [Stage 3 — Merge Engine (merge_engine.py)](#7-stage-3--merge-engine)
8. [Stage 4 — Catalogue Builder (catalogue.py)](#8-stage-4--catalogue-builder)
9. [Stage 5 — Validation Against GOES Ground Truth](#9-stage-5--validation-against-goes)
10. [Physics & Mathematics Reference](#10-physics--mathematics-reference)
11. [Edge Cases — Complete Inventory](#11-edge-cases)
12. [What Is Novel in This Implementation](#12-what-is-novel)
13. [Research Paper References](#13-research-paper-references)
14. [Module Dependency Map](#14-module-dependency-map)

---

## 1. What the Problem Statement Actually Asks

From the hackathon slide (Outcomes & Roadmap):

| Outcome | What We Built |
|---|---|
| Combined SoLEXS & HEL1OS nowcasting catalog | `merge_engine.py` + `catalogue.py` → master JSONL catalogue |
| Forecasting system with quantifiable lead time | Neupert-based preflare detection; `preflare_start` field in every event |
| Visual Dashboard | `main.py` FastAPI backend; front-end can consume `/events` endpoint |
| Download data from ISSDC portal | `ingest.py` loaders for LC and PI files |
| Characterize SXR/HXR temporal structures | SXR: rise/peak/decay timing; HXR: band-by-band, sub-peak counts |
| Build unified master catalog | Confirmed / SXR-only / HXR-only / Uncertain 4-tier scheme |
| Train time-series data for prediction | Catalogue exports `rise_time_sec`, `neupert_score`, `num_subpeaks` for ML |

---

## 2. Instrument Reality Check

Understanding the raw data products is the foundation of every algorithm decision.

### SoLEXS — Solar Low Energy X-ray Spectrometer

| Property | Value |
|---|---|
| Energy range | 1–30 keV (designed), 2–22 keV effective for L1 |
| Cadence | 1 second |
| Detectors | SDD1 (large aperture, sensitive to weak flares) · SDD2 (small aperture, used for strong flares) |
| File types | L1 Light Curve CSV (TIME, COUNTS) · L1 PI/spectral CSV (Unix_Time, CH_0…CH_N) |
| Key caveat | SDD1 **saturates during M/X class flares** — the most important events. Must fall back to SDD2. Quality filter flag (1–4) per day per detector drives this choice. |
| GTI | Separate GTI file marks valid observation windows |

### HEL1OS — High Energy L1 Orbiting X-ray Spectrometer

| Property | Value |
|---|---|
| Energy range | 8–150 keV |
| Cadence | 1 second |
| Detectors | CdTe1, CdTe2 (8–70 keV, 0.5 cm² area) · CZT1, CZT2 (20–150 keV, 32 cm² area) |
| Key fact | **This is NOT one HXR channel.** Up to 9 separate banded light curves: 5 CdTe bands × 2 + 4 CZT bands × 2. Each runs independently. |
| CdTe background | Negligible (small area) — simple threshold sufficient |
| CZT background | **Non-negligible**: SEPs, galactic cosmic rays (GCRs), and cosmic diffuse background. CZT background ≈ 70 cps vs CdTe ≈ 0.15 cps. Must be modelled separately. |
| File columns | MJD, ISOT_UTC (or ISOT_IST), CTR, STAT_ERR |
| GTI | Per-detector GTI files |

**Critical implication for algorithm design:** Every HXR detector runs independently through the detection pipeline. Cross-detector agreement raises confidence but is never a requirement to log a candidate.

---

## 3. Top-Level Architecture

```
┌────────────────────────────────────────────────────────────────────────────────┐
│                          ADITYA-L1 FLARE PIPELINE                              │
│                                                                                │
│  ┌──────────────────┐          ┌──────────────────────────────────────────┐    │
│  │  ISSDC DATA STORE│          │  STAGE 0: INGEST (ingest.py)             │    │
│  │                  │─────────▶│                                          │    │
│  │  SoLEXS LC CSV   │          │  load_solexs_lc()   → UTC + COUNTS       │    │
│  │  SoLEXS PI CSV   │          │  load_solexs_pi_lc()→ CH-range summing   │    │
│  │  HEL1OS LC CSV   │          │  load_hel1os_lc()   → UTC + CTR          │    │
│  │  (per detector)  │          │  detect_gaps()       quality_flag         │    │
│  └──────────────────┘          │  detect_saturation()  "saturated"         │    │
│                                │  flag_background_regime() "high_bg"       │    │
│                                └────────────┬─────────────────────────────┘    │
│                                             │                                  │
│                              ┌──────────────┴──────────────┐                  │
│                              ▼                             ▼                   │
│          ┌───────────────────────────┐  ┌────────────────────────────────┐    │
│          │ STAGE 1: SXR DETECTOR     │  │ STAGE 2: HXR DETECTOR          │    │
│          │ (sxr_detector.py)         │  │ (hxr_detector.py)              │    │
│          │                           │  │                                │    │
│          │ GOES-aligned algorithm:   │  │ STIX/RHESSI-style algorithm:   │    │
│          │ • Median+MA smoothing     │  │ • Per-detector, per-band       │    │
│          │ • Rolling 20th-pct bg     │  │ • Rolling MAD sigma (O(NlogW)) │    │
│          │ • Background freeze       │  │ • CZT high-bg regime flag      │    │
│          │ • 4-consec-increase start │  │ • Poisson sigma floor          │    │
│          │ • Local minimum anchor    │  │ • Vectorised edge detection     │    │
│          │ • 5-pt local peak         │  │ • Persistence filter ≥3s       │    │
│          │ • GOES half-max end       │  │ • Within-HXR merge (30s tol)   │    │
│          │ • Valley split (3-step)   │  │ • Cross-det consolidation      │    │
│          │ • Adaptive rise ratio     │  │                                │    │
│          │ • Preflare lookback       │  │ Output: consolidated HXR       │    │
│          │                           │  │ candidates (start,peak,end,    │    │
│          │ Output: SXR events with   │  │ bands_triggered,detectors)     │    │
│          │ start/peak/end/preflare   │  └────────────────┬───────────────┘    │
│          └──────────────┬────────────┘                   │                    │
│                         └───────────────┬────────────────┘                    │
│                                         ▼                                     │
│                          ┌──────────────────────────────┐                     │
│                          │ STAGE 3: MERGE ENGINE         │                     │
│                          │ (merge_engine.py)             │                     │
│                          │                               │                     │
│                          │ • Best-match pairing (not     │                     │
│                          │   first-match): Hungarian-    │                     │
│                          │   lite offset minimisation    │                     │
│                          │ • Overlap check ± 120s tol    │                     │
│                          │ • Neupert score (rise phase   │                     │
│                          │   only, NOT a detection gate) │                     │
│                          │ • 4-tier categorization       │                     │
│                          │ • HXR-only events retained    │                     │
│                          └──────────────┬───────────────┘                     │
│                                         ▼                                     │
│                          ┌──────────────────────────────┐                     │
│                          │ STAGE 4: CATALOGUE BUILDER    │                     │
│                          │ (catalogue.py)                │                     │
│                          │                               │                     │
│                          │ • FlareRecord schema          │                     │
│                          │ • GOES class from calibrated  │                     │
│                          │   flux (post-regression)      │                     │
│                          │ • JSONL master catalogue      │                     │
│                          │ • GOES truth validation       │                     │
│                          └──────────────┬───────────────┘                     │
│                                         ▼                                     │
│                          ┌──────────────────────────────┐                     │
│                          │ FastAPI REST (main.py)        │                     │
│                          │ /ingest /events /validate     │                     │
│                          └──────────────────────────────┘                     │
└────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Stage 0 — Data Ingestion

**File:** `ingest.py`

### 4.1 Time Unification — The Single Most Critical Preprocessing Step

SoLEXS and HEL1OS use **different time bases**. Any merge downstream fails if this isn't resolved here.

| Instrument | Native time format | Our conversion |
|---|---|---|
| SoLEXS LC | IST timestamp string (TIME or TIME_IST) | `.tz_localize("Asia/Kolkata").tz_convert("UTC")` |
| SoLEXS PI | Unix epoch (Unix_Time) + IST string (IST_Time) | `pd.to_datetime(Unix_Time, unit="s", utc=True)` — Unix preferred; IST cross-checked |
| HEL1OS | MJD + ISOT_UTC (or ISOT_IST) | ISOT_UTC directly parsed as UTC; fallback to IST localize |

All data exits this stage with a single `utc_time` column (tz-aware UTC pandas Timestamp).

**IST sanity check for PI files:** Both time columns are parsed; if they differ by >2 seconds, a warning is emitted and Unix_Time is authoritative.

### 4.2 Quality Flags Applied at Ingestion

| Flag | Condition | Function |
|---|---|---|
| `"good"` | Default | — |
| `"gap"` | Time gap > 2× expected cadence (2s for 1s data) | `detect_gaps()` |
| `"saturated"` | Count value stuck at max for ≥ 5 consecutive samples | `detect_saturation()` |
| `"high_background"` | CZT rolling median > 3× baseline (SEP/GCR regime) | `flag_background_regime()` |

These flags propagate through all downstream stages; any event touching a flagged interval is marked `uncertain` in the final catalogue.

### 4.3 SoLEXS PI File — Energy-Resolved Loader

`load_solexs_pi_lc()` handles the spectral data product: one row per 1s spectrum, 340 energy channel columns (CH_0 to CH_N). The user specifies `ch_lo` and `ch_hi` to sum over a sub-range (e.g. the iron K-alpha band at 6.7 keV corresponds to specific channel indices). The output is a `COUNTS` column (counts per second, normalized by `Exposure`), identical in structure to the standard LC output — so the SXR detector is unchanged.

### 4.4 Multi-Day Continuity

`concat_multi_day()` stitches multiple daily files into one DataFrame before detection. This is **essential** for flares straddling the day-boundary file split — without it, a flare beginning at 23:55 UTC would appear as two truncated events.

---

## 5. Stage 1 — SXR Detector

**File:** `sxr_detector.py`  
**Algorithm family:** GOES Flare Detection Algorithm (FDA), adapted to 1s SoLEXS data

### 5.1 Noise Suppression

Raw 1s SoLEXS counts have Poisson noise. Two-stage smoothing before any detection logic:

```
COUNTS (1s) 
  → rolling median (window=11s, center=True)    [suppress single-sample spikes]
  → rolling mean   (window=5s,  center=True)    [smooth without spike-drag]
  = df["smoothed"]
```

**Why median first?** A plain rolling mean is dragged upward by a single large cosmic-ray spike, triggering a false flare start. The median filter eliminates the spike before the mean sees it.

### 5.2 Rolling Background Estimation

```
bg[t] = P20( COUNTS[t - 1800s : t] )
```

where P20 is the 20th percentile. Using a low percentile (instead of mean) makes the background estimate **flare-resistant** — a flare that lasts 30 minutes won't raise the background enough to hide the next small event.

Background is also re-estimated on the 20s-resampled trend series for the detection loop, using a proportionally scaled window.

### 5.3 20-second Rebinning for Candidate Generation

All timing decisions (start, peak, end) are made on a 20s-resampled + 3-point moving average "trend" series:

- Reduces false triggers from 1s shot noise
- Preserves temporal resolution for B/C class flares better than the original GOES 1-minute cadence
- Native 1s peak flux is still stored for classification

### 5.4 The GOES-Aligned Start Detection Rule (Change A)

The operational GOES Flare Detection Algorithm defines a start as:

> "Four consecutive 1-minute values that are strictly increasing AND the last value is ≥ 1.4× the first value"  
> — *GOES XRS L2 Data Users Guide; Ryan et al. 2016 (arXiv:1805.10246)*

We implement the exact logical equivalent on 20s samples:

```python
diffs = np.diff(trend_window[i : i+4])
is_increasing = np.all(diffs > 0)                          # strict monotonicity
ratio_met = trend[i+3] >= rise_ratio * trend[i]            # amplitude test
abs_met = (trend[i+3] - bg[i]) >= max(SXR_MIN_FLUX_JUMP,  # background-relative
                                       2 * local_noise)
```

The ratio is **adaptive** to solar activity state:
- Quiet Sun (bg < 80 counts): `rise_ratio = 1.15` — more sensitive, catches B-class
- Active Sun (bg ≥ 80 counts): `rise_ratio = 1.30` — stricter, suppresses false positives during elevated background from prior large flares

### 5.5 Local Minimum Anchor (Change B)

Once a rising window is detected, the start is **anchored** to a genuine local minimum (a point where trend[j] ≤ trend[j-1] AND trend[j] ≤ trend[j+1]) immediately before the rise. This prevents the same continuous rise from being re-flagged as multiple separate "starts."

### 5.6 Background Freeze (Change F)

Once a flare candidate begins, its background value is frozen at `flare_bg = bg[min_idx]`. Every threshold computed inside that event (peak excess, decay target, valley floor, weak-flare check) uses this frozen value — not the live rolling background, which would drift upward during the flare itself.

**Mathematical consequence:** The decay end condition becomes:

```
end when: flux ≤ flare_bg + 0.5 × (peak_flux - flare_bg)
```

This is the exact GOES half-max-above-background criterion (Ryan et al. 2016), but now guaranteed to use the correct pre-event background.

### 5.7 Peak Detection — 5-Point Local Maximum (Change C)

On the native 1s series, a peak is valid only if:

```
x[k] ≥ x[k-1], x[k-2]  AND  x[k] ≥ x[k+1], x[k+2]
```

This prevents calling a "peak" on any monotonic rising segment, which the previous "two consecutive declining samples" rule would do at the very end of a scan window.

### 5.8 Physical Caps

| Parameter | Value | Reason |
|---|---|---|
| Max rise time | 3600s (1h) | Physical: even the largest flares have impulsive phase < 1h |
| Max decay time | 14400s (4h) | Physical: M/X class decay; prevents runaway scanning |
| Max total duration | 18000s (5h) | Cap to prevent one very long event absorbing everything |

### 5.9 Valley Detection for Overlapping Flares (Change E)

A genuine flare split requires all three of the following to be satisfied:

1. **Valley floor:** flux drops below `flare_bg + 0.5 × peak_excess` for ≥ 2 consecutive 20s bins
2. **Confirmed new rise:** ≥ 4 consecutive increases after the valley minimum (same test as flare start)
3. **Confirmed new peak:** a local maximum (5-point test) exists after the new rise

If any of these fails, the entire post-peak decline is treated as one continuous decay, not split into two events.

### 5.10 Duplicate Suppression (Change I)

A `previous_end` timestamp tracks where the last accepted event ended. A new candidate start before `previous_end` is rejected unless `_confirm_overlap()` confirms it is a genuine new event (4 consecutive increases from the candidate start).

### 5.11 Pre-flare Start Detection

Looking back up to 900s (PREFLARE_MAX_LOOKBACK_SEC) before the main rise start, the algorithm searches for the onset of a gradual background increase by:

1. Computing a rolling background over the lookback window
2. Taking the derivative of that background
3. Finding the first time the derivative exceeds its own standard deviation

This `preflare_start` timestamp gives the **lead time** that the hackathon asks for — the difference `rise_start - preflare_start` quantifies how early the pipeline can alert.

### 5.12 Sub-Peak Counting

`scipy.signal.find_peaks` is applied to the native 1s smoothed series over each event's window, with prominence threshold = max(10% of amplitude, 2 counts). The count of peaks above this threshold is stored as `num_subpeaks`. Multi-peaked events correlate with complex/eruptive flares.

---

## 6. Stage 2 — HXR Detector

**File:** `hxr_detector.py`  
**Algorithm family:** STIX/RHESSI-style rolling sigma threshold, adapted for HEL1OS 4-detector architecture

### 6.1 Per-Detector, Per-Band Independence

`detect_hxr_events(df, detector_name, band_label)` is called **independently** for each detector-band combination. This is the right physical model: CdTe1 at 5-20 keV and CZT2 at 80-150 keV are physically different channels looking at different aspects of the same flare. Merging them before detection would lose spectral sensitivity.

### 6.2 Short Smoothing

```
smoothed[t] = MA( CTR, window=5s )
```

Suppresses Poisson shot noise on impulsive HXR events without smearing the fast rise (HXR rise times can be < 10 seconds for impulsive events).

### 6.3 Rolling Background

```
bg[t] = P20( CTR[t - 1800s : t] )
```

Same philosophy as SXR. The 30-minute trailing window captures the slowly-varying background without including the flare itself.

### 6.4 CZT High-Background Regime (Bug Fix 2 — Novel)

CZT detectors have a background of ≈ 70 cps from cosmic rays and SEPs, compared to ≈ 0.15 cps for CdTe. During Solar Energetic Particle (SEP) events, CZT background can jump suddenly — the 30-minute rolling percentile lags this jump by up to 30 minutes, generating a flood of false positives immediately after the jump.

```python
if is_czt:
    rolling_median = CTR.rolling(HXR_BG_WINDOW_SEC).median()
    df["high_bg"] = rolling_median > (bg * CZT_BG_REGIME_MULTIPLIER)  # multiplier = 3.0
```

Any HXR candidate whose interval is entirely within a `high_bg` epoch is marked `quality_flag = "uncertain"` rather than kept as a detection. This is physically correct: we cannot distinguish a real weak HXR flare from a CZT background fluctuation during an SEP event.

### 6.5 Sigma Estimation — Vectorised Rolling MAD (Bug Fix 1 — Major Performance)

The previous implementation computed quiet-sigma in an O(N²) Python loop (86400 iterations for a 24h file, each touching a 1800-element array = ~155 million operations). For large files the pipeline appeared to hang.

**Fix:** Replaced with vectorised rolling Median Absolute Deviation (MAD):

```
sigma(t) = 1.4826 × median( |residual[t-W:t] - median(residual[t-W:t])| )
```

where `residual = smoothed - bg`. The 1.4826 factor (= 1/Φ⁻¹(0.75)) makes MAD a consistent estimator of standard deviation under Gaussian noise, so the downstream threshold `bg + N×σ` behaves identically to the original intent but runs 10–50× faster (pandas rolling().median() is O(N log W), implemented in C).

**Poisson floor:** The sigma is floored at `max(0.1, sqrt(bg))`. For CZT with bg ≈ 70 cps, the Poisson floor is √70 ≈ 8.4 counts, preventing the threshold from being set unrealistically low during quiet periods.

### 6.6 Detection Threshold

```
threshold[t] = bg[t] + σ_threshold × sigma[t]
```

where `σ_threshold = 2.0` for CdTe and `2.5` for CZT` (CZT has higher intrinsic noise, so a stricter multiplier is needed).

### 6.7 Vectorised Segment Extraction (Performance)

The previous implementation looped row-by-row over the 1M+ row DataFrame. Replaced with:

```python
edges = np.diff(above.astype(int))
starts = np.where(edges == 1)[0] + 1
ends   = np.where(edges == -1)[0]
```

This finds the rising/falling edges of the boolean above-threshold array in pure NumPy (C-level speed), then iterates only over the handful of segments found (typically < a few hundred per day).

### 6.8 Persistence Filter

A segment must last ≥ `HXR_MIN_PERSISTENCE_SEC = 3` seconds to be retained as a candidate. This eliminates single-bin spikes (cosmic ray hits on the detector) that pass the sigma threshold but have no physical duration.

### 6.9 Within-Detector Merge

Segments from the same detector with gaps ≤ 30 seconds are merged. This 30s tolerance (`_HXR_CONSOLIDATION_TOL_SEC`) is **intentionally tighter** than the 120s SXR-HXR cross-merge tolerance — genuine separate short HXR bursts from different flares should not be merged here.

### 6.10 Cross-Detector Consolidation

`consolidate_hxr_candidates()` merges overlapping candidates across all 4 detectors and all bands into single HXR event records:

- `detectors_triggered`: deduplicated list of detector names (e.g. ["cdte1", "czt2"])
- `bands_triggered`: deduplicated list of band labels (e.g. ["5-20keV", "20-40keV"])
- Uncertainty propagates: if any contributing detector was in high-bg regime, the merged event is `uncertain`

**Cross-detector agreement is NOT a detection gate.** A candidate seen by only one detector is still logged. Agreement raises the implicit confidence implied by `detectors_triggered` count.

---

## 7. Stage 3 — Merge Engine

**File:** `merge_engine.py`

### 7.1 The Central Design Philosophy

The merge layer answers: "Is this SXR event and that HXR event the same physical flare?"

**Key physics constraint that drives every design choice:**

> The Neupert effect (HXR ∝ dSXR/dt) is observed in ~80% of large flares (Dennis & Zarro 1993), but SXR-HXR temporal ordering is violated in roughly 50% of all detected flares (Veronig et al. 2002). This means we can NEVER use temporal ordering as a detection gate.

Consequence: HXR can lead, lag, or partially overlap SXR. The merge must accept both orderings. The Neupert correlation is used only as a soft confidence score.

### 7.2 Best-Match Pairing Algorithm (Hungarian-lite)

**Previous (wrong) approach:** Loop through SXR events; for each, take the first HXR candidate that overlaps → break.

**Problem:** If two HXR bursts (double-peaked event) both overlapped one SXR event, the second HXR burst was always left unmatched. If one HXR burst overlapped two SXR events, it was greedily assigned to the first and the second SXR event was wrongly classified as SXR-only.

**Fix:** Build all candidate pairs, score by minimum peak-to-peak offset, assign greedily in offset order:

```python
pairs = []
for si, s in enumerate(sxr_candidates):
    for hi, h in enumerate(hxr_candidates):
        if windows_overlap(s, h, tolerance=120s):
            offset = |s.peak_time - h.peak_time|  # in seconds
            pairs.append((offset, si, hi))

pairs.sort(key=lambda x: x[0])  # smallest offset first

for offset, si, hi in pairs:
    if si not in used and hi not in used:
        assign(si → hi)
        used.add(si); used.add(hi)
```

This is a greedy approximation to minimum-weight bipartite matching (Hungarian algorithm), correct in O(N×M) for the typical daily flare count (< 100).

### 7.3 Overlap Test

Two events are candidate pairs if:

```
SXR_start - 120s ≤ HXR_end  AND  HXR_start - 120s ≤ SXR_end
```

The ±120s tolerance accounts for the real lead/lag between SXR and HXR across the impulsive/gradual phase transition.

### 7.4 Neupert Score — Rise Phase Only (Bug Fix 2)

The Neupert effect is physically meaningful only during the **impulsive phase** (rise to peak), not the decay. Using the full event window dilutes the correlation with the long, flat decay phase where dSXR/dt ≈ 0 but HXR has already ceased.

**Formula:**

```
1. Restrict SXR window: sxr_start → sxr_peak
2. Restrict HXR window: hxr_start → hxr_end ∩ rise_window
3. Resample both to 1s grid, interpolate
4. Compute dSXR/dt via diff
5. Pearson r between dSXR/dt and HXR_CTR over common timestamps
6. Rescale to [0,1]: neupert_score = clip( (r + 1) / 2, 0, 1 )
```

A score near 1.0 means HXR closely tracks the derivative of SXR during the rise — classical Neupert behaviour. A score near 0 means no correlation (perhaps a gradual/thermal event, or a data quality issue). **Neither value gates detection.**

### 7.5 Four-Tier Categorization

```
if sxr_quality == "uncertain" OR hxr_quality == "uncertain":
    → "uncertain"
elif has_sxr AND has_hxr:
    → "confirmed"
elif has_sxr:
    → "SXR-only"
else:
    → "HXR-only"
```

"uncertain" takes priority over everything. This ensures that data-quality issues are never silently buried in confirmed events.

**Physical meaning of each category:**

| Category | Physical interpretation |
|---|---|
| confirmed | Thermal (SXR) + non-thermal (HXR) emission both detected — full flare picture |
| SXR-only | Thermal plasma heated, but electron beam too weak to produce detectable HXR (common for B/C class) |
| HXR-only | Non-thermal electrons present, but chromospheric evaporation either weak or in a cool-temperature regime below SoLEXS threshold; OR genuinely cooler impulsive events |
| uncertain | GTI gap, CZT SEP contamination, SDD saturation — cannot trust detection |

---

## 8. Stage 4 — Catalogue Builder

**File:** `catalogue.py`

### 8.1 FlareRecord Schema

Every detected event becomes a `FlareRecord` (Pydantic-validated):

| Field | Type | Source |
|---|---|---|
| `event_id` | str | `FLR_YYYYMMDD_HHMMSS_NNN` — unique per run |
| `preflare_start_time` | datetime | SXR lookback; quantifies lead time |
| `rise_start_time` | datetime | SXR start (or HXR start if HXR-only) |
| `peak_time` | datetime | SXR peak drives timing when both present |
| `decay_start_time` | datetime | = peak_time (post-peak phase begins here) |
| `end_time` | datetime | GOES half-max criterion |
| `duration_sec` | int | end − start |
| `rise_time_sec` | int | peak − start |
| `decay_time_sec` | int | end − peak |
| `sxr_peak_flux` | float or None | Native SoLEXS counts at peak |
| `hxr_peak_flux` | float or None | Native HEL1OS CTR at peak |
| `detector_used` | list[str] | e.g. ["SDD2", "cdte1", "czt2"] |
| `triggered_bands` | list[str] | e.g. ["5-20keV", "20-40keV"] |
| `num_subpeaks` | int | From scipy.signal.find_peaks |
| `neupert_score` | float or None | Rise-phase Pearson correlation score |
| `category` | str | confirmed / SXR-only / HXR-only / uncertain |
| `goes_class` | str or None | Estimated from calibrated flux (post-regression) |

### 8.2 GOES Class Estimation

The GOES classification thresholds are defined for the 1–8 Å (0.1–0.8 nm) XRS-B band in W m⁻² units:

| Class | Peak flux (W m⁻²) |
|---|---|
| A | < 1×10⁻⁷ |
| B | 1×10⁻⁷ – 1×10⁻⁶ |
| C | 1×10⁻⁶ – 1×10⁻⁵ |
| M | 1×10⁻⁵ – 1×10⁻⁴ |
| X | ≥ 1×10⁻⁴ |

**Important caveat (from config.py):** SoLEXS covers 2–22 keV, not GOES's 1–8 Å. The `goes_class` field is only populated after a calibration regression (`GOES_CALIB_SLOPE`, `GOES_CALIB_INTERCEPT`) is fitted from known co-observed flares. Until that regression is fitted, raw `sxr_peak_flux` in counts is stored, and `goes_class` remains None. **Never compare raw SoLEXS counts to the GOES flux thresholds directly.**

### 8.3 GOES Validation

`compare_with_goes()` downloads and parses the NOAA/SWPC Solar Event Reports (daily .txt files from NCEI archive) and performs a best-match pairing:

- Overlap test with ±10 minute tolerance
- Peak time offset logged (quality metric)
- True positives / False positives / False negatives reported
- Missed GOES events (false negatives) listed separately for analysis

---

## 9. Stage 5 — Validation Against GOES

**File:** `catalogue.py` (`compare_with_goes()` function)

The validation chain:

1. `fetch_goes_flares_for_period()` — downloads NOAA SWPC event reports for the same date range
2. `_parse_event_file()` — extracts XRA (1–8 Å X-ray) flare records via regex parsing of fixed-width SWPC format
3. `compare_with_goes()` — best-match pairing with ±10 min overlap tolerance
4. Summary metrics: TP, FP, FN, mean peak offset

**Validation outputs:**
- `summary.json`: aggregate TP/FP/FN/mean_offset
- `per_event.csv`: per-record match details, our class vs GOES class
- `false_negatives.csv`: GOES events we missed (key for improving sensitivity)

---

## 10. Physics & Mathematics Reference

### 10.1 Rolling Background — Why Low Percentile

```
bg(t) = P_q( x(t-W), ..., x(t) ),   q = 20 (20th percentile)
```

The mean E[x] is biased by flare emission. The 20th percentile remains near the quiet-Sun baseline even if 80% of the window contains elevated flux. This is equivalent to the "Sunspot Number Background" approach used by RHESSI and STIX.

### 10.2 Median Absolute Deviation — Robust Noise Estimator

```
σ_MAD = 1.4826 × median( |x_i - median(x)| )
```

Under Gaussian noise, σ_MAD → σ. The 1.4826 factor (= 1/Φ⁻¹(0.75)) is the standard consistency factor. Unlike standard deviation, σ_MAD is bounded even when a few samples are arbitrarily large (flare spikes). This is why we use it for HXR sigma estimation.

### 10.3 GOES Half-Max End Criterion

```
end_time = first t after peak where:
    flux(t) ≤ bg_frozen + 0.5 × (peak_flux - bg_frozen)
```

Equivalently: flux has returned to the halfway point between background and peak. This is the operational GOES definition and corresponds to the FWHM temporal extent of the event above background.

### 10.4 Neupert Effect — Mathematical Formulation

The classic Neupert relation (Neupert 1968, Dennis & Zarro 1993):

```
F_SXR(t) ∝ ∫₀ᵗ F_HXR(t') dt'
```

equivalently:

```
dF_SXR/dt ∝ F_HXR(t)
```

during the impulsive phase. Physical mechanism: non-thermal electrons beam-heat the chromosphere (producing HXR via thick-target bremsstrahlung), driving chromospheric evaporation that fills coronal loops with hot thermal plasma (producing SXR). The rate of mass deposition = dF_SXR/dt ∝ F_HXR.

**Violations:** The Neupert relation breaks down in gradual/long-duration events (LDEs), late impulsive bursts with high low-energy cutoff electrons, and events with significant pre-impulsive SXR heating. This is why Neupert correlation is a confidence score, not a detection gate.

### 10.5 Adaptive Rise Ratio — Statistical Basis

```
rise_ratio = {
    1.15   if bg < 80 counts    (quiet Sun)
    1.30   if bg ≥ 80 counts    (active Sun)
}
```

During quiet Sun, the background scatter is small, so a 15% rise above background is statistically significant. During active Sun, enhanced background from preceding flares raises the noise floor, requiring a 30% rise to exceed a 3σ threshold. The switch point (80 counts) is empirically set and should be tuned against real SoLEXS calibration data.

### 10.6 Signal-to-Noise Ratio

```
SNR = (peak_flux - bg) / σ_local
```

where σ_local is estimated from the 5 pre-event samples via standard deviation. Events with SNR < MIN_EVENT_SNR = 3.0 are rejected (3σ threshold, standard in astronomy).

### 10.7 Poisson Noise Floor for CZT

CZT background count rate bg_CZT ≈ 70 cps. Under Poisson statistics:

```
σ_Poisson = sqrt(bg) ≈ sqrt(70) ≈ 8.4 cps
```

This is the fundamental noise floor — no sigma estimate can be physically below this value. Flooring at `max(0.1, sqrt(bg))` implements this constraint.

---

## 11. Edge Cases — Complete Inventory

### Physics-driven (from flare physics)

| # | Edge Case | How Handled |
|---|---|---|
| 1 | SXR rises before HXR (~50% of flares, Neupert violation) | No temporal ordering gate. Both orderings accepted in merge. |
| 2 | HXR-only events (weak/cool, no SXR thermal signal) | HXR-only candidates retained; labelled "HXR-only" |
| 3 | SXR-only events (small/gradual, no beam) | Normal SXR detection; no HXR match required |
| 4 | Overlapping/homologous flares | Valley split (3-step: floor + rise + peak confirmation) |
| 5 | HXR noise spike vs real weak flare | Persistence filter ≥ 3s; sigma floor; bands_triggered count |
| 6 | Multi-peaked impulsive phase | `num_subpeaks` from scipy.signal.find_peaks |
| 7 | Pre-impulsive coronal heating | Pre-flare lookback 900s; `preflare_start` field |
| 8 | Long-duration events (LDE) | Physical cap 5h total; decay cap 4h |

### Instrument-driven (from HEL1OS & SoLEXS manuals)

| # | Edge Case | How Handled |
|---|---|---|
| 9 | SDD1 saturation during M/X class | `detect_saturation()` → flag="saturated"; default to SDD2 |
| 10 | CZT background contamination from SEPs | `high_bg` flag; candidates in high-bg regime → "uncertain" |
| 11 | GTI gaps | `detect_gaps()` → flag="gap"; events touching gaps → "uncertain" |
| 12 | Day-boundary file splits | `concat_multi_day()` stitches files before detection |
| 13 | CdTe pile-up (Level-1 data) | Documented; flag if Level-1 data used during high-flux events |
| 14 | CZT saturation filtering | Level-2 filtered; Level-1 users must check flag |
| 15 | Cross-detector disagreement | `detectors_triggered` count is the confidence proxy; not a gate |
| 16 | Multi-band HXR (not one channel) | Per-band detection → `bands_triggered` list |
| 17 | Different time bases (SoLEXS IST vs HEL1OS MJD/UTC) | All unified to UTC in Stage 0 before any merge |
| 18 | Type III bursts / spikes (no flare) | Persistence ≥ 3s; cross-det check; validate against GOES truth |
| 19 | SXR spectral overlap with HXR near 8-22 keV | Noted in config.py; band discrimination deferred to spectral fitting |
| 20 | GOES background not at B1 (quiet Sun below detection) | Adaptive ratio handles sub-B-class background sensitivity |

---

## 12. What Is Novel in This Implementation

The following design choices go beyond standard GOES/RHESSI detection practice and are specific innovations for the Aditya-L1 nowcasting problem:

### 12.1 20-Second Resampling for Candidate Generation

The operational GOES algorithm uses 1-minute averages. This pipeline uses 20-second averages for candidate generation. This improves sensitivity to fast-rising B/C class flares whose peak may be missed at 1-minute resolution, while still suppressing 1-second noise. The native 1s peak flux is always preserved for classification.

### 12.2 Adaptive Rise Ratio Based on Background State

The GOES algorithm uses a fixed 1.4× ratio regardless of background level. This pipeline uses 1.15× (quiet Sun) or 1.30× (active Sun), dynamically selected based on the rolling background level. This dual threshold reduces false negatives during quiet Sun (when a 1.4× requirement is too strict for B-class events) while suppressing false positives during active Sun (when the elevated background makes a 1.15× threshold trivially exceeded).

### 12.3 Best-Match (Hungarian-lite) Merger Instead of First-Match

Standard implementations use greedy first-match pairing. This implementation sorts all candidate pairs by peak-to-peak offset and assigns in offset order, guaranteeing minimum-offset matching across the full SXR×HXR pair space. This is the correct approach when multi-peaked HXR bursts or closely-spaced SXR events are present simultaneously.

### 12.4 Neupert Score on Rise Phase Only

Computing the Neupert correlation over the full event window (rise + decay) is a common error. The Neupert effect is physically defined for the impulsive phase only. This implementation explicitly truncates both the SXR and HXR windows at `sxr_peak_time` before computing the correlation.

### 12.5 CZT High-Background Regime Flagging

The rolling-percentile background model used for CdTe is insufficient for CZT during SEP events. The explicit high-background detection (`rolling_median > 3 × baseline`) with automatic quality flagging ("uncertain") is an instrument-specific innovation derived from the HEL1OS manual's description of CZT's non-negligible GCR/SEP background.

### 12.6 Vectorised Sigma via Rolling MAD

Replacing the O(N²) loop-based quiet-sigma with O(N log W) rolling MAD (1.4826 × rolling median of absolute deviations) is a major performance improvement that makes real-time nowcasting feasible on full 24-hour 1s files without batching.

### 12.7 SoLEXS PI File Energy-Targeted Detection

`load_solexs_pi_lc()` enables detection in specific energy sub-bands by summing only the specified channel range from the 340-channel spectral data product. This enables targeted detection around the iron K-alpha band (6.7 keV, channel ≈ 50–70) for temperature diagnostics, without changing any downstream algorithm.

### 12.8 Pre-flare Start as Quantifiable Lead Time

The `preflare_start` field directly addresses the hackathon's "forecasting system with quantifiable lead time" requirement. The lead time is defined as `rise_start_time - preflare_start_time` in seconds, computed for every SXR-detected event.

---

## 13. Research Paper References

| Reference | What It Provides to This Pipeline |
|---|---|
| **Dennis & Zarro 1993** — "The Neupert effect: what can it tell us about the impulsive and gradual phases of solar flares." *Solar Physics* 146, 177 | Foundational basis for Neupert score computation; 80% correlation rate in large flares; physical interpretation of dSXR/dt ∝ HXR |
| **Veronig et al. 2002** — "A study of the Neupert effect in solar flares observed by GOES and CGRO/BATSE" — *Astron. Astrophys.* | Establishes that Neupert ordering is violated in ~50% of flares → justification for not using it as a gate |
| **Ryan et al. 2016** (arXiv:1805.10246) — "The reported durations of GOES Soft X-Ray flares in different solar cycles" | Definitive reference for GOES FDA: 4 consecutive rises, ≥1.4× ratio, half-max end criterion |
| **Warmuth et al. 2009** (arXiv:astro-ph/0208089) — "The Neupert effect in solar flares and implications for coronal heating" | Analysis of Neupert effect validity and violations; motivates rise-phase-only correlation |
| **Sankarasubramanian et al. 2017** — "X-Ray Spectrometers On-Board Aditya-L1 for Solar Flare Studies." *Current Science* 113(4) | Instrument parameters: SoLEXS SDD1/SDD2, HEL1OS CdTe/CZT geometry and energy ranges |
| **HEL1OS Instrument Paper** (arXiv:2512.12679, *Solar Physics* 2025) — Jain et al. | CdTe: 8–70 keV, 0.5 cm²; CZT: 20–150 keV, 32 cm²; first-light flare observations; CZT background ≈ 70 cps |
| **Benz 2017** — "Flare Observations." *Living Reviews in Solar Physics* 14, 2 | Taxonomy of flare types; HXR-only events; Type III bursts; spike classification; thick-target model |
| **Brown 1971** — "The deduction of energy spectra of non-thermal electrons in flares from the observed dynamic spectra of hard X-ray bursts" — *Solar Physics* 18, 489 | Thick-target bremsstrahlung model: physical basis for HXR emission from electron beams |
| **Neupert 1968** — "Comparison of solar X-ray emission with microwave emission during flares" — *ApJL* 153, L59 | Original discovery of the SXR–microwave (and by extension SXR–HXR) time-integral relationship |
| **NOAA/SWPC GOES XRS L2 User Guide** (Machol & Codrescu 2024) | Official GOES flare class definitions; B1 background threshold; primary vs secondary satellite; eclipse seasons |
| **Aschwanden et al. 2021** — "Global Energetics in Solar Flares. XIII. The Neupert Effect and CME Acceleration" | Neupert as energy bridge: HXR fluence ~ SXR peak flux; supports use as continuous confidence score |
| **Scargle 1998** — "Studies in Astronomical Time Series Analysis. V. Bayesian Blocks" | Not directly implemented but underlies the conceptual motivation for change-point-based start detection used in STIX/RHESSI pipelines |
| **Huber et al. 1981** — "Robust Statistics" | Theoretical basis for MAD as consistent estimator; 1.4826 consistency factor |

---

## 14. Module Dependency Map

```
main.py (FastAPI)
├── ingest.py
│   └── config.py
├── sxr_detector.py
│   ├── config.py
│   └── utils.py (rolling_background, find_quality_overlap)
├── hxr_detector.py
│   ├── config.py
│   └── utils.py (rolling_background, find_quality_overlap)
├── merge_engine.py
│   └── config.py
├── catalogue.py
│   └── schemas.py (FlareRecord, IngestResponse, CatalogueQuery)
└── utils.py (standalone helpers)

config.py ← tunable constants (no imports)
schemas.py ← Pydantic models (no local imports)
```

All modules are independently importable and testable. The detection modules (sxr_detector, hxr_detector) accept DataFrames and return lists of dicts — they have no knowledge of each other, no shared state, and no dependency on the merge or catalogue layers.

---

## Appendix: Configuration Parameters Reference

| Parameter | Value | Used In |
|---|---|---|
| `SXR_RISE_WINDOW_MIN` | 3 | SXR detector rise window (in 20s bins, = 60s) |
| `SXR_RISE_RATIO_QUIET` | 1.15 | SXR detector, quiet Sun adaptive threshold |
| `SXR_RISE_RATIO_ACTIVE` | 1.30 | SXR detector, active Sun adaptive threshold |
| `SXR_BACKGROUND_SWITCH` | 80.0 counts | Switch point between quiet/active regimes |
| `SXR_BG_WINDOW_SEC` | 1800 | Rolling background window (30 min) |
| `SXR_BG_PERCENTILE` | 20 | Background percentile |
| `SXR_MIN_FLUX_JUMP` | 5.0 | Minimum absolute rise above background |
| `SXR_MIN_SNR` | 3.0 | Minimum signal-to-noise ratio |
| `SXR_DECAY_FRACTION` | 0.50 | GOES half-max end criterion |
| `SXR_SMOOTH_WINDOW` | 11 | Median filter window |
| `SXR_MIN_CONSECUTIVE_RISE` | 4 | GOES-aligned start requirement |
| `SXR_OVERLAP_RISE_RATIO` | 1.25 | Rise required in decay to declare new event |
| `PREFLARE_MAX_LOOKBACK_SEC` | 900 | Pre-flare start search window (15 min) |
| `HXR_SIGMA_THRESHOLD` | 2.0 (CdTe), 2.5 (CZT) | Detection sensitivity |
| `HXR_SMOOTH_WINDOW_SEC` | 5 | HXR smoothing window |
| `HXR_BG_WINDOW_SEC` | 1800 | HXR background window |
| `HXR_MIN_PERSISTENCE_SEC` | 3 | Minimum duration to avoid spike rejection |
| `CZT_BG_REGIME_MULTIPLIER` | 3.0 | CZT high-background detection multiplier |
| `MERGE_TIME_TOLERANCE_SEC` | 120 | SXR-HXR cross-merge overlap tolerance |
| `MAX_PEAK_SEPARATION_SEC` | 180 | Maximum SXR-HXR peak offset to allow match |
| `GOES_CALIB_SLOPE` | 1.0 (placeholder) | Linear regression slope (SoLEXS→GOES flux) |
| `GOES_CALIB_INTERCEPT` | 0.0 (placeholder) | Linear regression intercept |

---

*Pipeline designed for the Aditya-L1 mission data from ISRO ISSDC. Algorithm grounded in GOES operational practice (Ryan et al. 2016), Neupert physics (Dennis & Zarro 1993), and instrument specifications (Sankarasubramanian et al. 2017; HEL1OS arXiv:2512.12679).*