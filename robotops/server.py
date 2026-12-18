"""Web platform: upload a log (or pick a sample), watch the agent investigate,
read the report, and inspect the telemetry behind it.

    python -m robotops serve        # http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse

from .anomaly import Anomaly, component_spec, detect_anomalies, load_profile, overall_status
from .rag import DocIndex
from .report import to_markdown
from .telemetry import TelemetryLog, downsample

ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = Path(os.environ.get("ROBOTOPS_SAMPLES_DIR", ROOT.parent / "samples"))
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_JOBS = 50
JOBS_DIR = Path(os.environ.get("ROBOTOPS_JOBS_DIR", ROOT.parent / "jobs"))  # finished jobs survive restarts

app = FastAPI(title="RobotOps AI", version="0.1.0")
INDEX = DocIndex.from_dir()
JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()


# ------------------------------------------------------------------ helpers
def _sibling(component: str) -> str | None:
    for a, b in load_profile()["sibling_pairs"]:
        if component == a:
            return b
        if component == b:
            return a
    return None


def chart_data(log: TelemetryLog, anomalies: list[Anomaly], max_charts: int = 4) -> list[dict]:
    """Pick the signals behind the most severe anomalies and package them for plotting."""
    picked: list[tuple[str, str]] = []
    for a in anomalies:
        # one chart per signal type, so a system-wide fault (all six joints) doesn't crowd out the root signal
        if a.signal and a.signal not in {s for _, s in picked} and a.signal in log.series.get(a.component, {}):
            picked.append((a.component, a.signal))
        if len(picked) >= max_charts:
            break
    charts = []
    for comp, sig in picked:
        series = [{"name": comp, "points": downsample(log.series[comp][sig], 400)}]
        sib = _sibling(comp)
        if sib and sig in log.series.get(sib, {}):
            series.append({"name": sib, "points": downsample(log.series[sib][sig], 400)})
        lim = component_spec(comp).get("limits", {}).get(sig) or {}
        limits = []
        for key, label in (("warn", "warn"), ("max", "critical"), ("min_warn", "warn"), ("min", "critical")):
            if key in lim:
                limits.append({"label": label, "value": lim[key]})
        for key, label in (("abs_warn", "warn"), ("abs_max", "critical")):
            if key in lim:
                limits += [{"label": label, "value": lim[key]}, {"label": label, "value": -lim[key]}]
        events = [e.to_dict() for e in log.filter_events("WARN") if e.src in (comp, "controller", "battery", "imu")]
        charts.append({"component": comp, "signal": sig, "unit": lim.get("unit", ""), "series": series,
                       "limits": limits, "events": events[:20]})
    return charts


def _new_job(log: TelemetryLog, mode: str, notes: str | None) -> str:
    anomalies = detect_anomalies(log)
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id,
        "created": time.time(),
        "log_name": log.name,
        "mode": mode,
        "status": "running",
        "events": [],
        "report": None,
        "markdown": None,
        "error": None,
        "stats": None,
        "overview": log.overview(),
        "detected_status": overall_status(anomalies),
        "anomalies": [a.to_dict() for a in anomalies],
        "charts": chart_data(log, anomalies),
    }
    with _LOCK:
        if len(JOBS) >= MAX_JOBS:
            oldest = min(JOBS.values(), key=lambda j: j["created"])
            JOBS.pop(oldest["id"], None)
        JOBS[job_id] = job
    threading.Thread(target=_run_job, args=(job, log, notes), daemon=True).start()
    return job_id


def _run_job(job: dict, log: TelemetryLog, notes: str | None) -> None:
    def on_event(ev: dict) -> None:
        if ev["type"] != "report":
            job["events"].append(ev)

    try:
        if job["mode"] == "local":
            from .agent import AgentError
            from .llm_local import LocalLLMAgent

            try:
                res = LocalLLMAgent(index=INDEX).diagnose(log, notes=notes, on_event=on_event)
            except AgentError as e:
                raise RuntimeError(str(e)) from None
            report, model = res.report, res.model
            stats = {"tool_calls": res.tool_calls, "seconds": res.seconds, "usage": res.usage, "free": True}
        elif job["mode"] == "offline":
            from .heuristic import diagnose_offline

            on_event({"t": 0.0, "type": "status", "text": "Running offline rule-based diagnosis (no LLM)"})
            report = diagnose_offline(log, INDEX)
            model, stats = "offline rule-based", {}
        else:
            import anthropic

            from .agent import AgentError, RobotOpsAgent

            try:
                res = RobotOpsAgent(index=INDEX).diagnose(log, notes=notes, on_event=on_event)
            except anthropic.AuthenticationError:
                raise RuntimeError("No valid Claude credentials. Run `ant auth login` or set ANTHROPIC_API_KEY, "
                                   "then restart the server, or use offline mode.") from None
            except AgentError as e:
                raise RuntimeError(str(e)) from None
            except anthropic.AnthropicError as e:
                raise RuntimeError(f"Claude API error: {e}") from None
            report, model = res.report, res.model
            stats = {"tool_calls": res.tool_calls, "seconds": res.seconds, "usage": res.usage}
        job["report"] = json.loads(report.model_dump_json())
        job["markdown"] = to_markdown(report, log.name, {"model": model})
        job["stats"] = {"model": model, **stats}
        job["status"] = "done"
    except Exception as e:  # surfaced to the UI
        job["error"] = str(e) or e.__class__.__name__
        job["status"] = "error"
    _save_job(job)


def _save_job(job: dict) -> None:
    try:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = JOBS_DIR / f"{job['id']}.json.tmp"
        tmp.write_text(json.dumps(job), encoding="utf-8")
        tmp.replace(JOBS_DIR / f"{job['id']}.json")
    except OSError:
        pass  # persistence is best-effort; the job is still served from memory


def _load_job(job_id: str) -> dict | None:
    if job_id in JOBS:
        return JOBS[job_id]
    if not job_id.isalnum():
        return None
    path = JOBS_DIR / f"{job_id}.json"
    if path.exists():
        job = json.loads(path.read_text(encoding="utf-8"))
        JOBS[job_id] = job
        return job
    return None


# ------------------------------------------------------------------ routes
@app.get("/")
def index() -> FileResponse:
    # no-cache: browsers revalidate, so UI updates show up without a hard refresh
    return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/config")
def config() -> dict:
    from .agent import claude_enabled

    from .llm_local import ollama_status

    return {"claude_enabled": claude_enabled(), "local_llm": ollama_status()}


@app.get("/api/samples")
def samples() -> list[dict]:
    truth = {}
    gt = SAMPLES_DIR / "ground_truth.json"
    if gt.exists():
        truth = json.loads(gt.read_text(encoding="utf-8"))
    return [
        {"name": p.name, "title": truth.get(p.stem, {}).get("title", p.stem), "size_kb": p.stat().st_size // 1024}
        for p in sorted(SAMPLES_DIR.glob("*.jsonl"))
    ]


@app.post("/api/jobs")
async def create_job(
    file: UploadFile | None = File(None),
    sample: str | None = Form(None),
    mode: str = Form("local"),
    notes: str | None = Form(None),
) -> dict:
    if mode not in ("local", "offline", "agent"):
        raise HTTPException(400, "mode must be 'local', 'offline' or 'agent'")
    if mode == "agent":
        from .agent import CLAUDE_DISABLED, claude_enabled

        if not claude_enabled():
            raise HTTPException(403, CLAUDE_DISABLED)
    if file is not None and file.filename:
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Log file is larger than 25 MB.")
        try:
            log = TelemetryLog.from_text(raw.decode("utf-8", errors="replace"), name=Path(file.filename).name)
        except ValueError as e:
            raise HTTPException(400, f"Could not parse log: {e}")
    elif sample:
        path = (SAMPLES_DIR / Path(sample).name).resolve()
        if path.parent != SAMPLES_DIR.resolve() or not path.exists():
            raise HTTPException(404, "Unknown sample.")
        log = TelemetryLog.from_path(path)
    else:
        raise HTTPException(400, "Upload a log file or choose a sample.")
    if notes and len(notes) > 4000:
        raise HTTPException(400, "Notes are limited to 4000 characters.")
    return {"job_id": _new_job(log, mode, notes or None)}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, since: int = 0) -> dict:
    job = _load_job(job_id)
    if not job:
        raise HTTPException(404, "Unknown job.")
    out = {k: v for k, v in job.items() if k != "events"}
    out["events"] = job["events"][since:]
    out["event_count"] = len(job["events"])
    return out


@app.get("/api/jobs/{job_id}/report.md", response_class=PlainTextResponse)
def get_report_md(job_id: str) -> str:
    job = _load_job(job_id)
    if not job or not job["markdown"]:
        raise HTTPException(404, "Report not ready.")
    return job["markdown"]


@app.get("/api/docs/search")
def docs_search(q: str, k: int = 5) -> list[dict]:
    return [{**c.to_dict(max_chars=600), "score": s} for c, s in INDEX.search(q, max(1, min(k, 10)))]


@app.get("/api/docs/chunk/{chunk_id:path}")
def docs_chunk(chunk_id: str) -> dict:
    c = INDEX.get(chunk_id)
    if not c:
        raise HTTPException(404, "Unknown chunk.")
    return c.to_dict()
