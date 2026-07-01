"""
merge_engine.py — SXR + HXR event merger with Neupert confidence scoring.

BUGS FOUND AND FIXED
─────────────────────
BUG-1  MERGER WAS FIRST-MATCH, NOT BEST-MATCH
        The previous loop broke on the first HXR candidate that overlapped
        an SXR event. If two HXR candidates both overlapped one SXR event
        (e.g. a double-peaked HXR burst), the second HXR candidate was always
        left unmatched. Conversely if one HXR candidate overlapped two SXR
        events (e.g. two B-class flares within 2 minutes), it was greedily
        assigned to the first SXR event and the second SXR event was logged
        as SXR-only — wrong.
        FIX: use best-match (minimum peak-to-peak offset) across all possible
        pairs, then assign greedily in offset order (Hungarian-lite). This is
        still O(N×M) which is fine for typical flare counts (< 100/day).

BUG-2  NEUPERT SCORE COMPUTED ON FULL SXR EVENT WINDOW
        The Neupert effect (HXR ∝ dSXR/dt) is physically meaningful only
        during the rise phase (impulsive phase), not the entire decay. Using
        the full event window diluted the correlation signal with the decay
        phase where dSXR/dt ≈ 0 but HXR emission has already ceased.
        FIX: Neupert score is computed only over the rise phase
        [sxr_start → sxr_peak] and the HXR window [hxr_start → hxr_end]
        intersected with the rise window.

BUG-3  _build_merged USED SXR TIMING ALWAYS, IGNORING HXR-ONLY EVENTS
        For HXR-only events (no matched SXR), _build_merged(None, hxr, None)
        correctly fell through to `src = hxr`, but then accessed
        src.get("preflare_start") which HXR candidates never populate.
        FIX: preflare_start is only set from SXR; HXR-only events get None.

BUG-4  DETECTORS_TRIGGERED INCLUDED EMPTY-STRING ENTRIES
        When sxr.get("detector") returned None or "", the list comprehension
        [sxr.get("detector")] produced [""] which was included in the
        deduplicated set, showing up as a blank detector in the catalogue.
        FIX: explicit None/empty guard.

BUG-5  NEUPERT SCORE AXIS LABELLING
        compute_neupert_score used "COUNTS" and "CTR" column names directly
        without checking they exist, raising KeyError for some data layouts.
        FIX: graceful column lookup with fallback.

DESIGN
──────
- SXR drives timing when both SXR and HXR are present.
- HXR-only events are retained — physically valid (weak/cool events).
- Neupert score is informational only — NEVER used as a detection gate.
  (~50% of real flares violate the expected SXR precedes HXR ordering.)
- categorize() uses a 4-tier scheme:
    confirmed  → both SXR and HXR, neither quality flag uncertain
    SXR-only   → SXR present, no HXR match, good quality
    HXR-only   → HXR present, no SXR match, good quality
    uncertain  → any involved detector flagged uncertain quality
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from datetime import timedelta
import config


def compute_neupert_score(
    sxr_df: pd.DataFrame,
    hxr_df: pd.DataFrame,
    sxr_peak_time=None,
) -> Optional[float]:
    """
    Correlate HXR flux with dSXR/dt over the SXR RISE phase only (BUG-2 fix).
    Returns Pearson r rescaled to [0, 1].
    Returns None if data insufficient.
    NEVER used as a detection gate.
    """
    if sxr_df is None or hxr_df is None or sxr_df.empty or hxr_df.empty:
        return None
    try:
        # Find SXR column (BUG-5 fix)
        sxr_col = "COUNTS" if "COUNTS" in sxr_df.columns else sxr_df.columns[-1]
        hxr_col = "CTR"    if "CTR"    in hxr_df.columns else hxr_df.columns[-1]

        sxr = sxr_df.set_index("utc_time")[sxr_col].resample("1s").interpolate()
        hxr = hxr_df.set_index("utc_time")[hxr_col].resample("1s").interpolate()

        # Restrict to rise phase if peak_time provided (BUG-2 fix)
        if sxr_peak_time is not None:
            sxr = sxr[sxr.index <= sxr_peak_time]
            hxr = hxr[hxr.index <= sxr_peak_time]

        common = sxr.index.intersection(hxr.index)
        if len(common) < 5:
            return None

        dsxr  = sxr.loc[common].diff().fillna(0)
        hxr_c = hxr.loc[common]
        corr  = np.corrcoef(dsxr.values, hxr_c.values)[0, 1]
        return float(np.clip((corr + 1) / 2, 0, 1))
    except Exception:
        return None


def merge_events(
    sxr_candidates: List[Dict],
    hxr_candidates: List[Dict],
    sxr_df: pd.DataFrame = None,
    hxr_df: pd.DataFrame = None,
) -> List[Dict]:
    """
    Best-match pairing of SXR and HXR candidates (BUG-1 fix).

    Matching rule: SXR and HXR windows overlap (within MERGE_TIME_TOLERANCE_SEC)
    and have minimum peak-to-peak time offset. Assigned greedily in offset order.
    HXR can lead OR lag SXR — both orderings accepted.
    """
    tol = timedelta(seconds=config.MERGE_TIME_TOLERANCE_SEC)

    # ── Build all candidate pairs with overlap + offset ────────────────────────
    pairs = []
    for si, s in enumerate(sxr_candidates):
        s_start = s["start_time"]
        s_end   = s.get("end_time", s["peak_time"])
        for hi, h in enumerate(hxr_candidates):
            h_start = h["start_time"]
            h_end   = h.get("end_time", h["peak_time"])
            # Overlap check with tolerance
            if s_start - tol <= h_end and h_start - tol <= s_end:
                offset = abs((s["peak_time"] - h["peak_time"]).total_seconds())
                pairs.append((offset, si, hi))

    # ── Greedy assignment: smallest offset first ───────────────────────────────
    pairs.sort(key=lambda x: x[0])
    used_sxr = set()
    used_hxr = set()
    assignments = {}   # sxr_index → hxr_index

    for offset, si, hi in pairs:
        if si not in used_sxr and hi not in used_hxr:
            assignments[si] = hi
            used_sxr.add(si)
            used_hxr.add(hi)

    # ── Build merged events ────────────────────────────────────────────────────
    events = []

    for si, s in enumerate(sxr_candidates):
        if si in assignments:
            hi = assignments[si]
            h  = hxr_candidates[hi]
            # Neupert score over rise phase only
            score = None
            if sxr_df is not None and hxr_df is not None:
                s_start = s["start_time"]
                s_peak  = s["peak_time"]
                s_end   = s.get("end_time", s["peak_time"])
                h_start = h["start_time"]
                h_end   = h.get("end_time", h["peak_time"])
                sxr_seg = sxr_df[
                    (sxr_df["utc_time"] >= s_start) &
                    (sxr_df["utc_time"] <= s_end)
                ]
                hxr_seg = hxr_df[
                    (hxr_df["utc_time"] >= h_start) &
                    (hxr_df["utc_time"] <= h_end)
                ]
                score = compute_neupert_score(sxr_seg, hxr_seg, s_peak)
            events.append(_build_merged(s, h, score))
        else:
            events.append(_build_merged(s, None, None))

    # ── HXR-only leftovers ─────────────────────────────────────────────────────
    for hi, h in enumerate(hxr_candidates):
        if hi not in used_hxr:
            events.append(_build_merged(None, h, None))

    return events


def _build_merged(
    sxr: Optional[Dict],
    hxr: Optional[Dict],
    neupert_score: Optional[float],
) -> Dict:
    if sxr and hxr:
        src = sxr   # SXR drives timing when both present
    else:
        src = sxr or hxr

    # BUG-3 fix: preflare_start only from SXR
    preflare = sxr.get("preflare_start") if sxr else None

    # BUG-4 fix: guard against empty detector string
    sxr_det = sxr.get("detector") if sxr else None
    sxr_dets = [sxr_det] if sxr_det else []
    hxr_dets = hxr.get("detectors_triggered", [hxr.get("detector", "")]) if hxr else []
    hxr_dets = [d for d in hxr_dets if d]   # drop empty strings

    return {
        "start_time"        : src["start_time"],
        "preflare_start"    : preflare,
        "peak_time"         : src["peak_time"],
        "end_time"          : src.get("end_time", src["peak_time"]),
        "sxr_peak_flux"     : sxr.get("peak_flux") if sxr else None,
        "hxr_peak_flux"     : hxr.get("peak_flux") if hxr else None,
        "num_subpeaks"      : max(
            sxr.get("num_subpeaks", 1) if sxr else 1,
            hxr.get("num_subpeaks", 1) if hxr else 1,
        ),
        "detectors_triggered": list(dict.fromkeys(sxr_dets + hxr_dets)),  # order-preserving dedup
        "bands_triggered"   : hxr.get("bands_triggered", []) if hxr else [],
        "neupert_score"     : neupert_score,
        "sxr_quality"       : sxr.get("quality_flag", "good") if sxr else "good",
        "hxr_quality"       : hxr.get("quality_flag", "good") if hxr else "good",
        "_has_sxr"          : sxr is not None,
        "_has_hxr"          : hxr is not None,
    }


def categorize(event: Dict) -> str:
    """
    Four-tier categorisation. 'uncertain' takes priority.

    confirmed  → SXR + HXR both present, both good quality
    SXR-only   → SXR present, no HXR match
    HXR-only   → HXR present, no SXR match
    uncertain  → any quality flag is uncertain (GTI gap, high-bg, saturation)
    """
    if event["sxr_quality"] == "uncertain" or event["hxr_quality"] == "uncertain":
        return "uncertain"
    if event["_has_sxr"] and event["_has_hxr"]:
        return "confirmed"
    if event["_has_sxr"]:
        return "SXR-only"
    return "HXR-only"