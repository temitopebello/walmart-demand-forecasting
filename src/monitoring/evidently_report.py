"""Weekly Evidently drift and fairness monitoring report.

Reads the training reference from `reports/data/features.parquet` and the
recent prediction audit log from `reports/audit/predictions.parquet`,
produces an Evidently HTML report plus a compact JSON summary for the
dashboard, and optionally serves the output directory on a lightweight
HTTP server.

Usage
-----
    python -m src.monitoring.evidently_report                    # one shot
    python -m src.monitoring.evidently_report --days 14          # longer window
    python -m src.monitoring.evidently_report --serve --port 8001 # serve

The `--serve` flag keeps the process running and exposes the reports at
`http://localhost:<port>/`, which is the entry point the Docker Compose
`monitoring` service uses.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd


REPO = Path(__file__).resolve().parents[2]
REF_DATA = REPO / "reports" / "data" / "features.parquet"
AUDIT_LOG = REPO / "reports" / "audit" / "predictions.parquet"
OUT_DIR = REPO / "reports" / "monitoring"

FAIRNESS_GAP_THRESHOLD = 0.10  # 10 percent, per Module 1 objective
PROTECTED_ATTR = "Type"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _load_reference() -> pd.DataFrame:
    if not REF_DATA.exists():
        raise FileNotFoundError(
            f"Training reference not found at {REF_DATA}. "
            "Run the Module 3 Prefect pipeline first."
        )
    return pd.read_parquet(REF_DATA)


def _load_recent_predictions(days: int) -> pd.DataFrame:
    if not AUDIT_LOG.exists():
        print(f"No audit log at {AUDIT_LOG}; emitting empty summary.")
        return pd.DataFrame()
    df = pd.read_parquet(AUDIT_LOG)
    if "timestamp" not in df.columns:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    cutoff = _utcnow() - timedelta(days=days)
    return df[df["timestamp"] >= cutoff].copy()


def _build_evidently_report(reference: pd.DataFrame, current: pd.DataFrame, out_path: Path) -> None:
    """Generate the Evidently HTML report. Lazy import so the module loads without evidently."""
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset, RegressionPreset
    except ImportError:
        print("evidently not installed; skipping HTML report.", file=sys.stderr)
        return

    report = Report(metrics=[DataDriftPreset(), RegressionPreset()])
    report.run(reference_data=reference, current_data=current)
    report.save_html(str(out_path))
    print(f"Evidently HTML report saved to {out_path}")


def _fairness_summary(current: pd.DataFrame) -> dict:
    """Group level Relative WMAE across the protected attribute.

    Mirrors the Module 4 fairness evaluation so the metric a stakeholder
    sees during monitoring is the same one they saw at launch.
    """
    needed = {PROTECTED_ATTR, "actual", "prediction"}
    if current.empty or not needed.issubset(current.columns):
        return {"status": "insufficient_data"}

    rows = []
    for name, g in current.groupby(PROTECTED_ATTR):
        abs_err = (g["actual"] - g["prediction"]).abs()
        mean_sales = g["actual"].mean()
        if not mean_sales or pd.isna(mean_sales):
            continue
        rows.append({
            "group": str(name),
            "n": int(len(g)),
            "mae": float(abs_err.mean()),
            "relative_wmae_pct": float((abs_err.mean() / mean_sales) * 100),
        })

    if not rows:
        return {"status": "insufficient_data"}

    rels = [r["relative_wmae_pct"] for r in rows]
    gap = (max(rels) - min(rels)) / max(rels) if max(rels) > 0 else 0.0
    return {
        "status": "ok",
        "per_group": rows,
        "relative_wmae_gap": gap,
        "threshold": FAIRNESS_GAP_THRESHOLD,
        "breach": bool(gap > FAIRNESS_GAP_THRESHOLD),
    }


def _write_summary(summary: dict, report_html: Path | None) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary["generated_at_utc"] = _utcnow().isoformat()
    if report_html and report_html.exists():
        summary["report_html"] = str(report_html.relative_to(REPO))
    summary_path = OUT_DIR / "latest_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"Monitoring summary saved to {summary_path}")
    return summary_path


def _serve(port: int) -> None:
    """Serve OUT_DIR on a lightweight HTTP server (for the Docker service)."""
    import http.server
    import os
    import socketserver

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(OUT_DIR)
    handler = http.server.SimpleHTTPRequestHandler
    with socketserver.TCPServer(("", port), handler) as httpd:
        print(f"Serving monitoring reports at http://0.0.0.0:{port}")
        httpd.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=7,
                        help="Window of recent predictions to analyse (default 7).")
    parser.add_argument("--serve", action="store_true",
                        help="After generating the report, serve OUT_DIR via HTTP.")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reference = _load_reference()
    current = _load_recent_predictions(days=args.days)

    report_html = OUT_DIR / f"evidently_report_{_utcnow():%Y%m%d}.html"
    if not current.empty:
        _build_evidently_report(reference, current, report_html)

    summary = _fairness_summary(current)
    _write_summary(summary, report_html if current is not None and not current.empty else None)

    if args.serve:
        _serve(args.port)


if __name__ == "__main__":
    main()
