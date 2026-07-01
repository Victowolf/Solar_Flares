"""
main.py — Aditya-L1 Flare Nowcasting Pipeline (standalone script)

HOW TO USE:
  1. Edit the INPUT CONFIGURATION section below — set your file paths.
  2. Run:  python main.py
  3. Outputs in the same folder as this script:
       catalogue.csv    — one row per flare, Excel-friendly
       catalogue.jsonl  — full schema, one JSON record per line

MULTI-FILE / MULTI-DAY:
  Add as many file paths as you need per detector list.
  All files for each detector are merged into one continuous series before detection.

  Example (one month of daily files):
      SOLEXS_FILES = [
          "data/solexs_2026_06_01.csv",
          "data/solexs_2026_06_02.csv",
          ...
      ]
"""

import csv
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

import catalogue
import hxr_detector
import ingest
import merge_engine
import sxr_detector

# =============================================================================
# ▼▼▼  INPUT CONFIGURATION — edit these paths  ▼▼▼
# =============================================================================

# SOLEXS L1 CSVs
SOLEXS_FILES = [
    "AL1_SOLEXS_20260616_SDD2_L1_IST.csv",
]

# HEL1OS CdTe1 light-curve CSVs
CDTE1_FILES = [
    "lightcurve_cdte1_HDU1.csv",
]

# HEL1OS CZT light-curve CSVs
CZT_FILES = [
    "lightcurve_czt1_HDU1.csv",
]

CZT_LABEL = "czt1"   # "czt1" or "czt2"

OUTPUT_DIR      = Path(__file__).parent
CATALOGUE_JSONL = OUTPUT_DIR / "catalogue.jsonl"
CATALOGUE_CSV   = OUTPUT_DIR / "catalogue.csv"

# =============================================================================
# ▲▲▲  END OF CONFIGURATION  ▲▲▲
# =============================================================================


def _check_files(paths: list, label: str) -> list:
    ok = []
    for p in paths:
        if Path(p).exists():
            ok.append(p)
        else:
            print(f"  [WARN] {label}: file not found → {p}")
    return ok


def _save_csv(records, path: Path):
    if not records:
        return
    fields = list(records[0].model_fields.keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            row = r.model_dump()
            for k, v in row.items():
                if isinstance(v, list):
                    row[k] = ";".join(str(x) for x in v)
                elif isinstance(v, datetime):
                    row[k] = v.isoformat()
            w.writerow(row)


def run():
    print("\n" + "=" * 65)
    print("  Aditya-L1 SXR/HXR Flare Nowcasting Pipeline")
    print("=" * 65)

    # ── Validate paths ────────────────────────────────────────────────────────
    solexs_paths = _check_files(SOLEXS_FILES, "SoLEXS")
    cdte1_paths  = _check_files(CDTE1_FILES,  "CdTe1")
    czt_paths    = _check_files(CZT_FILES,    "CZT")

    if not solexs_paths:
        print("\n[ERROR] No valid SoLEXS files found. Edit SOLEXS_FILES in main.py.")
        sys.exit(1)

    # ── Load & merge all files per detector ───────────────────────────────────
    print(f"\n[1/4] Loading data ...")

    solexs_df = ingest.load_and_merge_solexs_files(solexs_paths)
    t0, t1 = solexs_df["utc_time"].iloc[0], solexs_df["utc_time"].iloc[-1]
    print(f"  SoLEXS  : {len(solexs_df):>8,} samples   {t0}  →  {t1}")

    for flag in ["gap", "saturated", "high_background"]:
        n = int((solexs_df["quality_flag"] == flag).sum())
        if n:
            print(f"            ↳ {flag}: {n} samples flagged")

    hel1os_dfs = {}
    if cdte1_paths:
        hel1os_dfs["cdte1"] = ingest.load_and_merge_hel1os_files(cdte1_paths, "cdte1")
        df = hel1os_dfs["cdte1"]
        print(f"  CdTe1   : {len(df):>8,} samples   "
              f"{df['utc_time'].iloc[0]}  →  {df['utc_time'].iloc[-1]}")

    if czt_paths:
        hel1os_dfs[CZT_LABEL] = ingest.load_and_merge_hel1os_files(czt_paths, CZT_LABEL)
        df = hel1os_dfs[CZT_LABEL]
        print(f"  {CZT_LABEL.upper():<7} : {len(df):>8,} samples   "
              f"{df['utc_time'].iloc[0]}  →  {df['utc_time'].iloc[-1]}")

    # ── SXR detection ─────────────────────────────────────────────────────────
    print(f"\n[2/4] SXR detection (GOES-style on 1-min rebinned data) ...")
    sxr_cands = sxr_detector.detect_sxr_events(solexs_df)
    print(f"  SXR candidates : {len(sxr_cands)}")
    for c in sxr_cands:
        dur  = (c["end_time"] - c["start_time"]).total_seconds()
        rise = (c["peak_time"] - c["start_time"]).total_seconds()
        print(f"    start={c['start_time']}  peak={c['peak_time']}  "
              f"dur={dur/60:.1f}min  rise={rise/60:.1f}min  "
              f"flux={c['peak_flux']:.2f}  sub={c['num_subpeaks']}  q={c['quality_flag']}")

    # ── HXR detection ─────────────────────────────────────────────────────────
    print(f"\n[3/4] HXR detection (STIX-style, per detector independently) ...")
    hxr_cands = []
    if hel1os_dfs:
        per_det = {
            det: hxr_detector.detect_hxr_events(df, det)
            for det, df in hel1os_dfs.items()
        }
        for det, cands in per_det.items():
            print(f"  {det}: {len(cands)} candidates")
            for c in cands:
                dur = (c["end_time"] - c["start_time"]).total_seconds()
                print(f"    start={c['start_time']}  peak={c['peak_time']}  "
                      f"dur={dur:.0f}s  flux={c['peak_flux']:.2f}  q={c['quality_flag']}")
        hxr_cands = hxr_detector.consolidate_hxr_candidates(per_det)
        print(f"  Consolidated HXR events: {len(hxr_cands)}")
    else:
        print("  No HEL1OS files loaded — HXR detection skipped.")

    if not sxr_cands and not hxr_cands:
        print("\n[RESULT] No flare candidates detected in the provided data.")
        sys.exit(0)

    # ── Merge SXR + HXR ───────────────────────────────────────────────────────
    print(f"\n[4/4] Merging SXR+HXR, Neupert scoring, building catalogue ...")
    hxr_combined = None
    if hel1os_dfs:
        hxr_combined = (
            pd.concat(list(hel1os_dfs.values()), ignore_index=True)
            .sort_values("utc_time")
            .reset_index(drop=True)
        )

    merged  = merge_engine.merge_events(sxr_cands, hxr_cands, solexs_df, hxr_combined)
    records = [catalogue.build_record(e) for e in merged]

    # ── Save outputs ──────────────────────────────────────────────────────────
    catalogue.save_catalogue(records, str(CATALOGUE_JSONL))
    _save_csv(records, CATALOGUE_CSV)

    # ── Terminal summary ──────────────────────────────────────────────────────
    cats = Counter(r.category for r in records)
    print(f"\n{'=' * 65}")
    print(f"  CATALOGUE — {len(records)} flare events detected")
    print(f"{'=' * 65}")
    print(f"  confirmed   : {cats.get('confirmed', 0)}")
    print(f"  SXR-only    : {cats.get('SXR-only', 0)}")
    print(f"  HXR-only    : {cats.get('HXR-only', 0)}")
    print(f"  uncertain   : {cats.get('uncertain', 0)}")
    print(f"\n  Saved to:")
    print(f"    {CATALOGUE_CSV}")
    print(f"    {CATALOGUE_JSONL}")

    # ── Per-event table ───────────────────────────────────────────────────────
    if records:
        print()
        hdr = (f"{'EVENT_ID':<22} {'START (UTC)':<22} {'PEAK (UTC)':<22} "
               f"{'END (UTC)':<22} {'DUR(min)':>8} {'RISE(min)':>9} "
               f"{'SXR_FLUX':>9} {'HXR_FLUX':>9} {'CAT':<12} {'DETECTORS'}")
        print(hdr)
        print("-" * len(hdr))
        for r in records:
            dur  = r.duration_sec / 60
            rise = r.rise_time_sec / 60
            sxrf = f"{r.sxr_peak_flux:.2f}" if r.sxr_peak_flux is not None else "     -"
            hxrf = f"{r.hxr_peak_flux:.2f}" if r.hxr_peak_flux is not None else "     -"
            dets = ";".join(r.detector_used) if r.detector_used else "-"
            print(
                f"{r.event_id:<22} "
                f"{str(r.rise_start_time)[:19]:<22} "
                f"{str(r.peak_time)[:19]:<22} "
                f"{str(r.end_time)[:19]:<22} "
                f"{dur:>8.1f} {rise:>9.1f} "
                f"{sxrf:>9} {hxrf:>9} "
                f"{r.category:<12} {dets}"
            )
    print()


if __name__ == "__main__":
    run()