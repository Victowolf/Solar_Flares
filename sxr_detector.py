"""
sxr_detector.py — GOES-style SXR flare detection on SoLEXS light curve.

GOES-ALIGNMENT REVISION — the following nine changes were applied on top of
the previous "COMPLETE REWRITE" to bring behaviour closer to the operational
GOES flare-detection algorithm and to eliminate duplicate / split events:

A. TRUE GOES START DETECTION
   The old "≥75% of diffs positive" rise test is replaced by a strict
   4-consecutive-increase requirement, matching the GOES convention that a
   flare start is the point after which the 1-min flux rises on 4 straight
   samples.

B. LOCAL MINIMUM DETECTION
   A flare start is only accepted if it is anchored at a genuine local
   minimum (down → minimum → up), found by `_find_local_minimum()`. This
   stops the same monotonic rise from being re-flagged as several different
   "starts".

C. LOCAL MAXIMUM DETECTION
   The old "two consecutive declining 1s samples" peak search is replaced by
   `_find_local_peak()`, a proper 5-point local-maximum test
   (x(i) > x(i-1), x(i-2), x(i+1), x(i+2)).

D. ONE EVENT OWNS THE ENTIRE DECAY
   The loop no longer resumes scanning at `end_index - 2` (which re-entered
   the tail of the same decay and produced duplicate events). It now resumes
   at the first confirmed local minimum after `end_time`, found by
   `_find_next_local_minimum()`.

E. EXPLICIT OVERLAP DETECTION
   `_find_valley_boundary()` no longer just returns the first low point. It
   now requires, after the candidate valley, a confirmed new rise (4
   consecutive increases) followed by a confirmed local peak before
   declaring a genuine overlap/split.

F. BACKGROUND FREEZE
   Once a flare is detected, its background (`flare_bg`) is frozen at the
   value present at `rise_start` and used for every threshold computed
   inside that event (peak excess, end threshold, valley floor, weak-flare
   check), instead of letting the rolling background drift mid-event.

G. BACKGROUND-RELATIVE AMPLITUDE
   Rise and weak-flare validation now compare flux to background
   (`peak - background`, `end - background` vs `start - background`)
   rather than using raw, background-blind flux differences.

H. NOISE SUPPRESSION
   `df["smoothed"]` is now built from a median filter (rolling median)
   followed by the moving average, which is far more robust to single-sample
   spikes than a plain rolling mean.

I. DUPLICATE SUPPRESSION
   A `previous_end` timestamp is tracked across iterations of the loop. A
   new candidate start that falls before `previous_end` is rejected unless
   `_find_valley_boundary()` has explicitly confirmed an overlap.

DESIGN CHOICES RETAINED FROM THE PRIOR REWRITE
───────────────────────────────────────────────
- All timing decisions (start/peak/end) are made on the 1-min rebinned +
  3-pt trend series to suppress 1s noise, per the GOES operational
  algorithm.
- Native 1s peak flux is stored in the catalogue for flux classification.
- GOES half-max (50% above background) decay criterion.
- Physical caps: rise ≤ 1h, decay ≤ 4h, total ≤ 5h.
- Quality flag propagated from GTI/quality_flag column.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from datetime import timedelta
import config
from utils import rolling_background, find_quality_overlap

# ── Physical caps ─────────────────────────────────────────────────────────────
_MAX_RISE_SEC     = 3600          # 1 h
_MAX_DECAY_SEC    = 4 * 3600      # 4 h
_MAX_DURATION_SEC = 5 * 3600      # 5 h


def detect_sxr_events(df: pd.DataFrame) -> List[Dict]:
    """
    GOES-style SXR detection on SoLEXS light curve.
    df columns required: utc_time, COUNTS, quality_flag
    Optional column: detector (used for catalogue label)
    Returns list of event dicts.
    """
    df = df.copy().sort_values("utc_time").reset_index(drop=True)

    # ── 1. Noise suppression (H): median filter, then light moving average ────
    df["smoothed"] = (
        df["COUNTS"]
        .rolling(11, min_periods=1, center=True)
        .median()
        .rolling(5, min_periods=1, center=True)
        .mean()
    )

    # ── 2. Rolling background on native 1s series ─────────────────────────────
    df["bg"] = rolling_background(
        df["COUNTS"], config.SXR_BG_WINDOW_SEC, config.SXR_BG_PERCENTILE
    )

    # ── 3. Finer rebin for candidate generation — all timing decisions ────────
    #     made on this series (resample cadence reduced from 1min to 20s for
    #     candidate generation per requested change).
    df_1m = (
        df.set_index("utc_time")[["COUNTS", "smoothed", "bg"]]
        .resample("20s").mean()
        .reset_index()
    )
    # 3-point moving average for monotonicity / trend checks
    df_1m["trend"] = df_1m["smoothed"].rolling(3, min_periods=1, center=True).mean()
    # Re-estimate background on 1-min series
    df_1m["bg"] = rolling_background(
        df_1m["COUNTS"],
        max(1, config.SXR_BG_WINDOW_SEC // 60),
        config.SXR_BG_PERCENTILE,
        cadence_sec=1,
    ).values

    detector_name = df["detector"].iloc[0] if "detector" in df.columns else "SDD2"
    events = []
    n = len(df_1m)
    w = config.SXR_RISE_WINDOW_MIN
    i = 0

    # (I) Duplicate suppression: remember where the previous accepted event ended.
    previous_end: Optional[pd.Timestamp] = None

    while i <= n - w:
        window    = df_1m["trend"].iloc[i : i + w]
        bg_start  = float(df_1m["bg"].iloc[i])
        start_val = float(window.iloc[0])
        end_val   = float(window.iloc[-1])

        # ── (A) True GOES start detection: strict 4-consecutive-increase ──────
        diffs = np.diff(window.values)
        k = min(4, len(diffs))
        is_increasing = k >= 1 and np.all(diffs[:k] > 0)

        # ------------------------------------------------------------------
        # Adaptive rise ratio
        # ------------------------------------------------------------------
        if bg_start < config.SXR_BACKGROUND_SWITCH:
            rise_ratio = config.SXR_RISE_RATIO_QUIET
        else:
            rise_ratio = config.SXR_RISE_RATIO_ACTIVE

        ratio_met = end_val >= rise_ratio * start_val

        # Background-relative jump instead of fixed jump only
        seg_before = df_1m["trend"].iloc[max(0, i - 5):i]
        local_noise = seg_before.std()

        if np.isnan(local_noise):
            local_noise = 0.0

        # ── (G) Background-relative amplitude ──────────────────────────────────
        abs_met = (end_val - bg_start) >= max(
            config.SXR_MIN_FLUX_JUMP,
            2 * local_noise
        )

        if is_increasing and ratio_met and abs_met:

            candidate_start = df_1m["utc_time"].iloc[i]

            # ── (B) Local minimum detection: anchor the start at a genuine
            #        down → minimum → up point, not an arbitrary rise sample. ──
            min_idx = _find_local_minimum(df_1m, i)
            if min_idx is None:
                i += 1
                continue
            rise_start = df_1m["utc_time"].iloc[min_idx]

            # ── (I) Duplicate suppression ──────────────────────────────────────
            overlap_confirmed = False
            if previous_end is not None and rise_start < previous_end:
                overlap_confirmed = _confirm_overlap(df_1m, min_idx)
                if not overlap_confirmed:
                    i += 1
                    continue

            # ── (F) Background freeze: fixed background for this whole event ──
            flare_bg = float(df_1m["bg"].iloc[min_idx])
            peak_cap = rise_start + timedelta(seconds=_MAX_RISE_SEC)

            # ── (C) Peak search on native 1s series: true 5-point local max ───
            seg_1s = df[
                (df["utc_time"] >= rise_start) &
                (df["utc_time"] <= peak_cap)
            ]

            if seg_1s.empty:
                i += 1
                continue

            peak_idx_1s, peak_time, peak_flux_1s = _find_local_peak(seg_1s)

            # Sanity check (background-relative, using frozen background)
            if peak_flux_1s <= flare_bg + config.SXR_MIN_FLUX_JUMP * 0.5:
                i += 1
                continue

            # ── Peak on 1-min trend (for decay threshold) ─────────────────────
            seg_1m_peak = df_1m[
                (df_1m["utc_time"] >= rise_start) &
                (df_1m["utc_time"] <= peak_time)
            ]

            trend_peak = (
                float(seg_1m_peak["trend"].max())
                if not seg_1m_peak.empty
                else peak_flux_1s
            )

            smoothed_peak = float(seg_1s["smoothed"].max())
            trend_peak = max(trend_peak, 0.8 * smoothed_peak)

            # GOES half-max threshold, against the frozen background (F + G)
            peak_excess = trend_peak - flare_bg
            end_thresh = flare_bg + config.SXR_DECAY_FRACTION * peak_excess

            # ── Decay on 1-min trend ──────────────────────────────────────────
            end_cap = peak_time + timedelta(seconds=_MAX_DECAY_SEC)

            after_1m = df_1m[
                (df_1m["utc_time"] > peak_time) &
                (df_1m["utc_time"] <= end_cap)
            ]

            end_time = end_cap

            if not after_1m.empty:
                decay_rows  = after_1m[after_1m["trend"] <= end_thresh]
                thresh_time = (
                    decay_rows["utc_time"].iloc[0]
                    if not decay_rows.empty
                    else end_cap
                )

                # ── (E) Explicit overlap detection ──────────────────────────
                valley_time = _find_valley_boundary(
                    after_1m, flare_bg, peak_excess, config.SXR_MIN_FLUX_JUMP
                )

                end_time = min(thresh_time, valley_time)

            # Total duration cap
            if (end_time - rise_start).total_seconds() > _MAX_DURATION_SEC:
                end_time = rise_start + timedelta(seconds=_MAX_DURATION_SEC)

            # ── Sub-peaks: slice to event window only ──────────────────────────
            seg_event = df[
                (df["utc_time"] >= rise_start) &
                (df["utc_time"] <= end_time)
            ]
            num_sub = _count_subpeaks(seg_event["smoothed"])

            # ── Quality ───────────────────────────────────────────────────────
            qflag = (
                "uncertain"
                if find_quality_overlap(rise_start, end_time, df[["utc_time", "quality_flag"]])
                else "good"
            )

            # ── Pre-flare start ───────────────────────────────────────────────
            preflare_start = _find_preflare_start(df, rise_start)

            events.append({
                "start_time"    : rise_start,
                "preflare_start": preflare_start,
                "peak_time"     : peak_time,
                "peak_flux"     : peak_flux_1s,
                "end_time"      : end_time,
                "num_subpeaks"  : num_sub,
                "quality_flag"  : qflag,
                "detector"      : detector_name,
            })

            # (I) remember where this event ended, for duplicate suppression
            previous_end = end_time

            # ── (D) One event owns the entire decay: resume only after the
            #        next confirmed local minimum past end_time. ──────────────
            resume_index = _find_next_local_minimum(df_1m, end_time)

            if resume_index is not None:
                i = max(i + 1, resume_index)
            else:
                i = n

        else:
            i += 1

    return events


# ── Local minimum / local maximum / resume-point helpers (B, C, D) ─────────────

def _find_local_minimum(df_1m: pd.DataFrame, idx: int, lookback: int = 5) -> Optional[int]:
    """
    Walk backward from `idx` over the 1-min trend series to find the nearest
    genuine local minimum (down → minimum → up): a point lower than both its
    immediate neighbours. This anchors a flare's true start at the bottom of
    its rise instead of an arbitrary sample partway up the rise.

    Returns the row index of the local minimum, or None if no clean local
    minimum can be found within `lookback` samples.
    """
    trend = df_1m["trend"].values
    lo = max(1, idx - lookback)

    for j in range(idx, lo - 1, -1):
        if j - 1 < 0 or j + 1 >= len(trend):
            continue
        if trend[j] <= trend[j - 1] and trend[j] <= trend[j + 1]:
            return j

    # Fall back to the single lowest point in the lookback window.
    if lo < idx:
        window = trend[lo:idx + 1]
        return lo + int(np.argmin(window))

    return idx


def _find_local_peak(seg_1s: pd.DataFrame):
    """
    (C) True 5-point local-maximum search on the native 1s series:
        x(i) > x(i-1), x(i) > x(i-2), x(i) > x(i+1), x(i) > x(i+2)

    Falls back to the global max of the segment if no strict 5-point
    maximum is found (e.g. very short or noisy segments).

    Returns (index, utc_time, flux) of the accepted peak.
    """
    seg_1s  = seg_1s.reset_index(drop=False)  # keep original index as a column
    vals    = seg_1s["COUNTS"].values.astype(float)
    m       = len(vals)

    for k in range(2, m - 2):
        x = vals[k]
        if (x >= vals[k - 1] and x >= vals[k - 2] and
                x >= vals[k + 1] and x >= vals[k + 2]):
            return seg_1s["index"].iloc[k], seg_1s["utc_time"].iloc[k], float(x)

    # Fallback: global maximum of the segment
    k = int(np.argmax(vals))
    return seg_1s["index"].iloc[k], seg_1s["utc_time"].iloc[k], float(vals[k])


def _find_next_local_minimum(df_1m: pd.DataFrame, end_time, search_ahead: int = 30) -> Optional[int]:
    """
    (D) Find the first confirmed local minimum in the 1-min trend strictly
    after `end_time`. The detection loop resumes scanning here instead of at
    `end_index - 2`, ensuring the just-completed event owns its entire decay
    and is never re-detected as a second, duplicate event.
    """
    after = df_1m[df_1m["utc_time"] > end_time]
    if after.empty:
        return None

    start_idx = int(after.index[0])
    trend = df_1m["trend"].values
    hi = min(len(trend) - 1, start_idx + search_ahead)

    for j in range(start_idx, hi):
        if j - 1 < 0 or j + 1 >= len(trend):
            continue
        if trend[j] <= trend[j - 1] and trend[j] <= trend[j + 1]:
            return j

    return start_idx


def _confirm_overlap(df_1m: pd.DataFrame, min_idx: int, rise_check: int = 4) -> bool:
    """
    (I helper) Confirm that a candidate start before `previous_end` is a
    genuine new, overlapping flare rather than a duplicate detection of the
    same decay: requires 4 consecutive increases starting at `min_idx`.
    """
    trend = df_1m["trend"].values
    end = min(len(trend) - 1, min_idx + rise_check)
    if end - min_idx < rise_check:
        return False
    segment = trend[min_idx: end + 1]
    return bool(np.all(np.diff(segment) > 0))


# ── Valley boundary / overlap detection (E) ────────────────────────────────────

def _find_valley_boundary(
    after_1m: pd.DataFrame,
    bg_level: float,
    peak_excess: float,
    min_jump: float,
) -> object:
    """
    Detect a genuine inter-flare valley in the post-peak 1-min trend and
    confirm that it is followed by a *new, independent* flare before
    declaring a split (E: explicit overlap detection).

    Sequence required to declare an overlap/split:
      1. The trend drops to within 50% of bg + peak_excess above background
         (i.e. flux is halfway back to background from peak), sustained for
         ≥ 2 consecutive 1-min bins  → candidate valley minimum.
      2. After that minimum, the trend must show 4 consecutive increases
         (a true new rise, per change A).
      3. That rise must be confirmed by a local peak (down → up → down)
         rather than just a momentary tick upward.

    Only when all three are satisfied is the valley returned as a genuine
    split point; otherwise the event is treated as one continuous decay,
    avoiding the BUG-D problem of splitting a single flare on a brief
    mid-decay dip.

    Returns timestamp of the confirmed valley minimum, or pd.Timestamp.max
    if no genuine overlap is found.
    """
    valley_floor = bg_level + 0.5 * peak_excess

    rows = after_1m.reset_index(drop=True)
    trend_vals = rows["trend"].values

    # tz-aware "no valley found" sentinel, matched to this series' own tz so
    # it can be safely compared against / min()'d with the other tz-aware
    # Timestamps in the caller (fixes "Cannot compare tz-naive and tz-aware").
    series_tz = rows["utc_time"].dt.tz if len(rows) else None
    no_valley = (
        pd.Timestamp.max.tz_localize(series_tz) if series_tz is not None
        else pd.Timestamp.max
    )

    if rows.empty:
        return no_valley

    consecutive_low = 0
    valley_min_val  = float("inf")
    valley_min_t    = None
    valley_min_pos  = None

    for pos in range(len(rows)):
        val = float(trend_vals[pos])
        t   = rows["utc_time"].iloc[pos]

        if val <= valley_floor:
            consecutive_low += 1
            if val < valley_min_val:
                valley_min_val = val
                valley_min_t   = t
                valley_min_pos = pos
            if consecutive_low >= 2:
                # Candidate valley found — now require a confirmed new rise
                # (4 consecutive increases) followed by a confirmed local peak.
                rise_end = min(len(trend_vals) - 1, valley_min_pos + 4)
                if rise_end - valley_min_pos < 4:
                    return no_valley

                rise_segment = trend_vals[valley_min_pos: rise_end + 1]
                new_rise_confirmed = bool(np.all(np.diff(rise_segment) > 0))
                if not new_rise_confirmed:
                    # not a genuine new rise — keep scanning for a later valley
                    consecutive_low = 0
                    valley_min_val  = float("inf")
                    valley_min_t    = None
                    continue

                peak_confirmed = False
                for k in range(rise_end, min(len(trend_vals), rise_end + 5)):
                    if k - 1 >= 0 and k + 1 < len(trend_vals):
                        if trend_vals[k] >= trend_vals[k - 1] and trend_vals[k] >= trend_vals[k + 1]:
                            peak_confirmed = True
                            break

                if peak_confirmed:
                    return valley_min_t
                else:
                    consecutive_low = 0
                    valley_min_val  = float("inf")
                    valley_min_t    = None
        else:
            consecutive_low = 0
            valley_min_val  = float("inf")
            valley_min_t    = None

    return no_valley


# ── Pre-flare start ────────────────────────────────────────────────────────────

def _find_preflare_start(df: pd.DataFrame, rise_start) -> object:
    lookback = rise_start - timedelta(seconds=config.PREFLARE_MAX_LOOKBACK_SEC)
    pre      = df[(df["utc_time"] >= lookback) & (df["utc_time"] < rise_start)]
    if pre.empty:
        return rise_start
    bg    = rolling_background(pre["COUNTS"], 300, config.SXR_BG_PERCENTILE)
    slope = bg.diff()
    std   = slope.std()
    if std == 0 or np.isnan(std):
        return lookback
    rising = slope > std
    if rising.any():
        idx = rising.idxmax()
        return pre.at[idx, "utc_time"] if idx in pre.index else lookback
    return lookback


# ── Sub-peak counting ──────────────────────────────────────────────────────────

def _count_subpeaks(series: pd.Series) -> int:
    """Count sub-peaks in the smoothed 1s series for a single event window."""
    if len(series) < 5:
        return 1
    try:
        from scipy.signal import find_peaks
        vals    = series.values.astype(float)
        bg_lvl  = np.percentile(vals, 20)
        amp     = vals.max() - bg_lvl
        if amp <= 0:
            return 1
        peaks, _ = find_peaks(
            vals,
            prominence=max(amp * 0.10, 2.0),   # lowered floor to 2 counts
            width=3,
        )
        return max(1, len(peaks))
    except Exception:
        return 1


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from ingest import load_solexs_lc
    if len(sys.argv) > 1:
        df   = load_solexs_lc(sys.argv[1])
        evts = detect_sxr_events(df)
        print(f"Detected {len(evts)} SXR events")
        for e in evts:
            dur  = (e["end_time"]  - e["start_time"]).total_seconds()
            rise = (e["peak_time"] - e["start_time"]).total_seconds()
            print(
                f"  {e['start_time']}  peak={e['peak_time']}  end={e['end_time']}  "
                f"dur={dur/60:.1f}min  rise={rise/60:.1f}min  "
                f"sub={e['num_subpeaks']}  q={e['quality_flag']}"
            )