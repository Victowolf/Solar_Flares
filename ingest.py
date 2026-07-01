import pandas as pd
import numpy as np
from datetime import datetime, timezone
from typing import Optional, List
import config


def to_utc(value, fmt="unix") -> datetime:
    if fmt == "unix":
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    if fmt == "isot":
        return pd.Timestamp(value).to_pydatetime().replace(tzinfo=timezone.utc)
    if fmt == "mjd":
        return datetime.fromtimestamp((float(value) - 40587) * 86400, tz=timezone.utc)
    raise ValueError(f"Unknown fmt: {fmt}")


def detect_gaps(df: pd.DataFrame, expected_cadence_sec: float = 1.0) -> pd.DataFrame:
    df = df.copy()
    dt = df["utc_time"].diff().dt.total_seconds()
    df["quality_flag"] = np.where(dt > 2 * expected_cadence_sec, "gap", "good")
    return df


def detect_saturation(df: pd.DataFrame, col="COUNTS") -> pd.DataFrame:
    df = df.copy()
    max_val = df[col].max()
    run = (df[col] == max_val).astype(int)
    rolling_run = run.rolling(config.SDD_SATURATION_RUN_LENGTH).sum()
    df.loc[rolling_run >= config.SDD_SATURATION_RUN_LENGTH, "quality_flag"] = "saturated"
    return df


def flag_background_regime(df: pd.DataFrame, reference_baseline: float, col="CTR") -> pd.DataFrame:
    df = df.copy()
    rolling_bg = df[col].rolling(config.HXR_BG_WINDOW_SEC, min_periods=1).quantile(0.2)
    df.loc[rolling_bg > config.CZT_BG_REGIME_MULTIPLIER * reference_baseline, "quality_flag"] = "high_background"
    return df


def load_solexs_lc(filepath: str, detector: str = "SDD2") -> pd.DataFrame:
    df = pd.read_csv(filepath, comment="#")

    assert all(c in df.columns for c in config.SOLEXS_COLUMNS), \
        f"Missing columns in {filepath}"

    # TIME column contains IST timestamps
    df["utc_time"] = (
        pd.to_datetime(df["TIME"])
          .dt.tz_localize("Asia/Kolkata")
          .dt.tz_convert("UTC")
    )

    df["quality_flag"] = "good"
    df["detector"] = detector

    df = detect_gaps(df)
    df = detect_saturation(df, col="COUNTS")

    return (
        df[["utc_time", "COUNTS", "quality_flag", "detector"]]
        .sort_values("utc_time")
        .reset_index(drop=True)
    )


def load_hel1os_lc(filepath: str, detector_name: str, reference_baseline: Optional[float] = None) -> pd.DataFrame:
    df = pd.read_csv(filepath, comment="#")
    assert all(c in df.columns for c in config.HEL1OS_COLUMNS), f"Missing columns in {filepath}"
    df["utc_time"] = pd.to_datetime([to_utc(t, "isot") for t in df["ISOT"]])
    df["quality_flag"] = "good"
    df["detector"] = detector_name
    df = detect_gaps(df, expected_cadence_sec=1.0)
    if "czt" in detector_name.lower() and reference_baseline is not None:
        df = flag_background_regime(df, reference_baseline, col="CTR")
    return df[["utc_time", "CTR", "STAT_ERR", "quality_flag", "detector"]].sort_values("utc_time").reset_index(drop=True)


def concat_multi_day(dfs: List[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate multi-day DataFrames before detection — handles flares straddling midnight."""
    return pd.concat(dfs, ignore_index=True).sort_values("utc_time").reset_index(drop=True)


def load_and_merge_solexs_files(filepaths: List[str], detector: str = "SDD2") -> pd.DataFrame:
    """
    Load any number of SoLEXS CSVs (1 day, 1 month, or more) and return
    one continuous sorted DataFrame ready for detection.
    Duplicate timestamps are dropped (keeps first).
    """
    dfs = [load_solexs_lc(p, detector=detector) for p in filepaths]
    merged = concat_multi_day(dfs)
    merged = merged.drop_duplicates(subset="utc_time").reset_index(drop=True)
    return merged


def load_and_merge_hel1os_files(filepaths: List[str], detector_name: str,
                                  reference_baseline: Optional[float] = None) -> pd.DataFrame:
    """
    Load any number of HEL1OS CSVs for one detector and return one continuous DataFrame.
    Duplicate timestamps are dropped (keeps first).
    reference_baseline: if provided, used for CZT background-regime flagging.
                        If None, auto-estimated as median of the first file's CTR.
    """
    if reference_baseline is None and "czt" in detector_name.lower():
        # Auto-estimate baseline from first file's quiet period (lower 20th percentile)
        probe = pd.read_csv(filepaths[0], comment="#")
        reference_baseline = float(probe["CTR"].quantile(0.2)) if "CTR" in probe.columns else None

    dfs = [load_hel1os_lc(p, detector_name, reference_baseline) for p in filepaths]
    merged = concat_multi_day(dfs)
    merged = merged.drop_duplicates(subset="utc_time").reset_index(drop=True)
    return merged


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        df = load_solexs_lc(sys.argv[1])
        print(df.head(), "\n", df["quality_flag"].value_counts())