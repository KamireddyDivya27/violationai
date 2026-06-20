"""
ViolationAI — Analytics & Reporting
Generates violation statistics, heatmaps, and PDF reports.
"""
import json
import csv
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
from collections import Counter, defaultdict

from utils.config import ViolationType


class ViolationAnalytics:
    """
    Reads evidence JSON files and produces:
    - Summary statistics
    - Hourly / daily trend data
    - Per-camera breakdown
    - CSV export
    """

    def __init__(self, evidence_dir: str = "results/evidence"):
        self.evidence_dir = Path(evidence_dir)

    def load_records(self, camera_id: Optional[str] = None,
                     date: Optional[str] = None) -> List[dict]:
        """Load all JSON evidence records, optionally filtered."""
        records = []
        for f in self.evidence_dir.glob("*.json"):
            try:
                data = json.loads(f.read_text())
                if camera_id and data.get("camera_id") != camera_id:
                    continue
                if date and not data.get("timestamp_utc", "").startswith(date):
                    continue
                records.append(data)
            except Exception:
                continue
        return records

    def summary(self, records: Optional[List[dict]] = None) -> dict:
        """Return a summary dict of violation counts by type."""
        if records is None:
            records = self.load_records()
        by_type  = Counter(r.get("violation_type") for r in records)
        by_cam   = Counter(r.get("camera_id")      for r in records)
        by_hour  = Counter(r.get("timestamp_utc","")[:13] for r in records)

        return {
            "total":    len(records),
            "by_type":  dict(by_type),
            "by_camera": dict(by_cam),
            "by_hour":  dict(by_hour),
            "top_plate": Counter(
                r.get("license_plate") for r in records
                if r.get("license_plate")
            ).most_common(5),
        }

    def hourly_trend(self, records: Optional[List[dict]] = None) -> Dict[str, int]:
        """Returns {hour_str: count} for charting."""
        if records is None:
            records = self.load_records()
        trend = defaultdict(int)
        for r in records:
            hour = r.get("timestamp_utc","")[:13]
            if hour:
                trend[hour] += 1
        return dict(sorted(trend.items()))

    def export_csv(self, output_path: str = "results/violations_report.csv",
                   records: Optional[List[dict]] = None):
        """Export all violation records to CSV."""
        if records is None:
            records = self.load_records()
        if not records:
            print("[Analytics] No records to export.")
            return

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fields = ["record_id","violation_type","vehicle_class","license_plate",
                  "confidence","timestamp_utc","camera_id","gps_lat","gps_lon",
                  "evidence_hash"]
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
        print(f"[Analytics] Exported {len(records)} records → {output_path}")

    def print_summary(self):
        """Pretty-print summary to terminal."""
        records = self.load_records()
        s = self.summary(records)
        print("\n" + "="*55)
        print("  ViolationAI — Analytics Summary")
        print("="*55)
        print(f"  Total violations : {s['total']}")
        print()
        print("  By type:")
        for vtype, count in sorted(s["by_type"].items(), key=lambda x:-x[1]):
            bar = "█" * min(count, 30)
            print(f"    {vtype:<30} {bar} {count}")
        print()
        print("  Top offending plates:")
        for plate, count in s["top_plate"]:
            print(f"    {plate}  ×{count}")
        print("="*55)


if __name__ == "__main__":
    ViolationAnalytics("demo_output").print_summary()
