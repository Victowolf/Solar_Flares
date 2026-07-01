"""
catalogue.py — Build FlareEvent records, persist, compare vs GOES.

BUGS FIXED vs previous version:
  1. estimate_goes_class was applying GOES flux thresholds directly to raw
     SoLEXS count-rate values (e.g. 49 counts → "X490000"). SoLEXS counts
     are NOT in W/m² — the proxy formula needs the calibration regression
     first. Until that regression is fitted, goes_class is set to None with
     a clear label rather than emitting a physically meaningless number.
  2. goes_class label is now "UNCALIBRATED" if flux is available but
     regression hasn't been fitted, so the caller knows the field exists
     but is not reliable — prevents silently wrong science output.
"""

import math
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional
import config
from schemas import FlareEvent
from merge_engine import categorize

_CATALOGUE_PATH = Path("catalogue.jsonl")
_COUNTERS: Dict[str, int] = {}


# ── GOES class estimation ─────────────────────────────────────────────────────
# IMPORTANT: SoLEXS counts/sec ≠ GOES W/m² flux.
# The thresholds below (A/B/C/M/X) apply to GOES 1-8 Å band in W/m².
# We cannot map SoLEXS counts to GOES class without a calibration regression
# fitted against co-temporal GOES observations.
# Until GOES_CALIB_SLOPE / INTERCEPT are replaced with real fitted values,
# this function returns None so the catalogue is honest about what it knows.
_CALIB_FITTED = (config.GOES_CALIB_SLOPE != 1.0 or config.GOES_CALIB_INTERCEPT != 0.0)

_GOES_BANDS = [
    ("X", 1e-4, float("inf")),
    ("M", 1e-5,     1e-4),
    ("C", 1e-6,     1e-5),
    ("B", 1e-7,     1e-6),
    ("A",    0,     1e-7),
]


def estimate_goes_class(sxr_peak_flux: Optional[float]) -> Optional[str]:
    """
    Proxy GOES class via log-log regression.
    Returns None until calibration is fitted against real GOES overlap data.
    Once you have fitted GOES_CALIB_SLOPE and GOES_CALIB_INTERCEPT in config.py,
    set them to the fitted values and this will produce valid estimates.
    """
    if sxr_peak_flux is None or sxr_peak_flux <= 0:
        return None
    if not _CALIB_FITTED:
        # Regression not yet fitted — do not emit a physically wrong class
        return "UNCALIBRATED"
    log_flux = config.GOES_CALIB_SLOPE * math.log10(sxr_peak_flux) + config.GOES_CALIB_INTERCEPT
    flux_wm2 = 10 ** log_flux
    for cls, lo, hi in _GOES_BANDS:
        if lo <= flux_wm2 < hi:
            mult = flux_wm2 / lo if lo > 0 else flux_wm2 / 1e-8
            return f"{cls}{mult:.1f}"
    return None


def _make_event_id(peak_time: datetime) -> str:
    date_str = peak_time.strftime("%Y%m%d")
    _COUNTERS[date_str] = _COUNTERS.get(date_str, 0) + 1
    return f"FLR_{date_str}_{_COUNTERS[date_str]:03d}"


def build_record(merged_event: Dict) -> FlareEvent:
    cat        = categorize(merged_event)
    start      = merged_event["start_time"]
    peak       = merged_event["peak_time"]
    decay_start = peak   # convention: decay phase starts at peak
    end        = merged_event.get("end_time", peak)

    # Guard: end must be after peak (should always be true, but defensive)
    if end < peak:
        end = peak

    return FlareEvent(
        event_id           = _make_event_id(peak),
        preflare_start_time= merged_event.get("preflare_start"),
        rise_start_time    = start,
        peak_time          = peak,
        decay_start_time   = decay_start,
        end_time           = end,
        duration_sec       = int((end - start).total_seconds()),
        rise_time_sec      = int((peak - start).total_seconds()),
        decay_time_sec     = int((end - decay_start).total_seconds()),
        sxr_peak_flux      = merged_event.get("sxr_peak_flux"),
        hxr_peak_flux      = merged_event.get("hxr_peak_flux"),
        detector_used      = [d for d in merged_event.get("detectors_triggered", []) if d],
        triggered_bands    = merged_event.get("bands_triggered", []),
        num_subpeaks       = merged_event.get("num_subpeaks", 1),
        neupert_score      = merged_event.get("neupert_score"),
        category           = cat,
        goes_class         = estimate_goes_class(merged_event.get("sxr_peak_flux")),
    )


def save_catalogue(records: List[FlareEvent], path: str = None):
    p = Path(path) if path else _CATALOGUE_PATH
    # Always overwrite (not append) — prevents duplicate entries on re-runs
    with p.open("w") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")


def load_catalogue(path: str = None) -> List[FlareEvent]:
    p = Path(path) if path else _CATALOGUE_PATH
    if not p.exists():
        return []
    records = []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(FlareEvent.model_validate_json(line))
    return records


def compare_with_goes(my_catalogue: List[FlareEvent], goes_truth: List[Dict]) -> Dict:
    """
    Time-match our catalogue against GOES truth list.
    goes_truth: list of dicts with keys: start, peak, end (ISO strings or datetimes), goes_class (str).
    """
    from datetime import timedelta
    tol = timedelta(minutes=10)   # 10-min tolerance for matching (GOES uses minute cadence)
    results      = []
    matched_goes = set()

    for evt in my_catalogue:
        best_match = None
        best_offset = None
        best_j      = None

        for j, g in enumerate(goes_truth):
            def _dt(v):
                return datetime.fromisoformat(v) if isinstance(v, str) else v
            g_start = _dt(g["start"])
            g_peak  = _dt(g["peak"])
            g_end   = _dt(g["end"])

            # Check overlap within tolerance
            our_start = evt.rise_start_time
            our_end   = evt.end_time
            if our_start - tol <= g_end and g_start - tol <= our_end:
                off = abs((evt.peak_time - g_peak).total_seconds())
                if best_match is None or off < best_offset:
                    best_match  = g
                    best_offset = off
                    best_j      = j

        if best_match:
            matched_goes.add(best_j)
            results.append({
                "event_id"       : evt.event_id,
                "matched"        : True,
                "our_start"      : evt.rise_start_time.isoformat(),
                "our_peak"       : evt.peak_time.isoformat(),
                "our_end"        : evt.end_time.isoformat(),
                "goes_start"     : str(best_match["start"]),
                "goes_peak"      : str(best_match["peak"]),
                "goes_end"       : str(best_match["end"]),
                "peak_offset_sec": best_offset,
                "our_goes_class" : evt.goes_class,
                "real_goes_class": best_match.get("goes_class"),
                "category"       : evt.category,
            })
        else:
            results.append({
                "event_id"       : evt.event_id,
                "matched"        : False,
                "our_peak"       : evt.peak_time.isoformat(),
                "our_goes_class" : evt.goes_class,
                "real_goes_class": None,
                "category"       : evt.category,
            })

    fn_list = [goes_truth[j] for j in range(len(goes_truth)) if j not in matched_goes]
    tp      = sum(1 for r in results if r["matched"])
    fp      = len(results) - tp
    fn      = len(fn_list)
    mean_off = (
        sum(r["peak_offset_sec"] for r in results if r["matched"]) / tp
        if tp else None
    )

    return {
        "summary": {
            "total_our_events"  : len(my_catalogue),
            "total_goes_events" : len(goes_truth),
            "true_positives"    : tp,
            "false_positives"   : fp,
            "false_negatives"   : fn,
            "mean_peak_offset_sec": round(mean_off, 1) if mean_off else None,
        },
        "per_event"      : results,
        "false_negatives": fn_list,
    }