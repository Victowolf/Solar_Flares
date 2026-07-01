from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime


class FlareEvent(BaseModel):
    event_id: str
    preflare_start_time: Optional[datetime] = None
    rise_start_time: datetime
    peak_time: datetime
    decay_start_time: datetime
    end_time: datetime
    duration_sec: int
    rise_time_sec: int
    decay_time_sec: int
    sxr_peak_flux: Optional[float] = None
    hxr_peak_flux: Optional[float] = None
    detector_used: List[str]
    triggered_bands: List[str]
    num_subpeaks: int
    neupert_score: Optional[float] = None
    category: str  # confirmed / SXR-only / HXR-only / uncertain
    goes_class: Optional[str] = None


class IngestResponse(BaseModel):
    series_id: str
    instrument: str
    detector: Optional[str] = None
    n_samples: int
    start_time: datetime
    end_time: datetime
    gaps_detected: int


class CatalogueQuery(BaseModel):
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    category: Optional[str] = None
