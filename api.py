"""
ViolationAI — FastAPI REST Server
Endpoints for live frame analysis, evidence retrieval, and analytics.
"""
import cv2
import json
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from pipeline import ViolationAIPipeline
from utils.models import ViolationRecord

app = FastAPI(
    title="ViolationAI API",
    description="Automated Traffic Violation Detection",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singleton pipeline instance
_pipeline: Optional[ViolationAIPipeline] = None


def get_pipeline() -> ViolationAIPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = ViolationAIPipeline()
    return _pipeline


# ── Request / Response models ─────────────────────────────────────────

class ViolationResponse(BaseModel):
    record_id:      str
    violation_type: str
    vehicle_class:  str
    license_plate:  Optional[str]
    confidence:     float
    timestamp:      str
    camera_id:      str
    evidence_hash:  Optional[str]
    image_url:      Optional[str]


class AnalyticsSummary(BaseModel):
    total_violations: int
    by_type:          dict
    by_hour:          dict
    top_cameras:      List[dict]


# ── Endpoints ─────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok", "service": "ViolationAI", "timestamp": datetime.utcnow().isoformat()}


@app.post("/analyze/frame", response_model=List[ViolationResponse])
async def analyze_frame(
    file:      UploadFile = File(...),
    camera_id: str        = Query(default="CAM_001"),
    stop_line_y: float    = Query(default=0.65),
    no_parking:  bool     = Query(default=False),
):
    """
    Analyze a single image frame and return all detected violations.

    Upload a JPEG/PNG image; receive annotated violation records.
    """
    contents = await file.read()
    nparr    = np.frombuffer(contents, np.uint8)
    frame    = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    pipeline = get_pipeline()
    pipeline.camera_id       = camera_id
    pipeline.stop_line_y     = stop_line_y
    pipeline.no_parking_zone = no_parking

    result = pipeline.process_frame(frame)

    return [
        ViolationResponse(
            record_id      = r.record_id,
            violation_type = r.violation_type,
            vehicle_class  = r.vehicle_class,
            license_plate  = r.license_plate,
            confidence     = round(r.confidence, 3),
            timestamp      = r.timestamp.isoformat(),
            camera_id      = r.camera_id,
            evidence_hash  = r.evidence_hash,
            image_url      = f"/evidence/image/{Path(r.annotated_image_path).name}"
                             if r.annotated_image_path else None,
        )
        for r in result.violations
    ]


@app.get("/evidence/image/{filename}")
def get_evidence_image(filename: str):
    """Download an annotated evidence image by filename."""
    from utils.config import pipeline_cfg
    img_path = Path(pipeline_cfg.evidence_output_dir) / filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Evidence image not found")
    return FileResponse(str(img_path), media_type="image/jpeg")


@app.get("/evidence/metadata/{record_id}")
def get_evidence_metadata(record_id: str):
    """Retrieve JSON metadata for a specific violation record."""
    from utils.config import pipeline_cfg
    evidence_dir = Path(pipeline_cfg.evidence_output_dir)
    matches = list(evidence_dir.glob(f"*{record_id[:8]}*.json"))
    if not matches:
        raise HTTPException(status_code=404, detail="Record not found")
    return json.loads(matches[0].read_text())


@app.get("/analytics/summary", response_model=AnalyticsSummary)
def analytics_summary(camera_id: Optional[str] = None,
                       hours: int = 24):
    """
    Returns violation statistics for the last N hours.
    Aggregates from the evidence directory (production: queries PostgreSQL).
    """
    from utils.config import pipeline_cfg
    from collections import Counter

    evidence_dir = Path(pipeline_cfg.evidence_output_dir)
    records = []

    for meta_file in evidence_dir.glob("*.json"):
        try:
            data = json.loads(meta_file.read_text())
            records.append(data)
        except Exception:
            continue

    if camera_id:
        records = [r for r in records if r.get("camera_id") == camera_id]

    by_type = Counter(r.get("violation_type") for r in records)
    by_hour = Counter(
        r.get("timestamp_utc", "")[:13]   # "2026-06-18T14"
        for r in records
    )
    top_cameras = [
        {"camera_id": cam, "count": cnt}
        for cam, cnt in Counter(r.get("camera_id") for r in records).most_common(10)
    ]

    return AnalyticsSummary(
        total_violations = len(records),
        by_type          = dict(by_type),
        by_hour          = dict(by_hour),
        top_cameras      = top_cameras,
    )


@app.get("/analytics/heatmap")
def analytics_heatmap():
    """
    Returns violation GPS coordinates for heatmap rendering.
    Production: queries PostGIS for spatial aggregation.
    """
    from utils.config import pipeline_cfg
    import json

    evidence_dir = Path(pipeline_cfg.evidence_output_dir)
    points = []

    for meta_file in evidence_dir.glob("*.json"):
        try:
            data = json.loads(meta_file.read_text())
            if data.get("gps_lat") and data.get("gps_lon"):
                points.append({
                    "lat":  data["gps_lat"],
                    "lon":  data["gps_lon"],
                    "type": data["violation_type"],
                })
        except Exception:
            continue

    return {"type": "FeatureCollection", "features": points}
