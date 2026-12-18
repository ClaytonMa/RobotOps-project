# RobotOps AI — Robot Troubleshooting Agent

An AI agent that diagnoses robot failures from **telemetry logs, controller events and robot documentation**, then writes a structured troubleshooting report.

It doesn't ask an LLM to guess from a pasted log. A Python backend parses the telemetry, runs deterministic anomaly detectors and retrieves from the service manual. Claude then investigates through **tool calls** that run that code, and finishes with a **schema-constrained report**.

```
 log (.jsonl / .csv)
   │
   ▼
 telemetry.py ── parse, normalize, derive tracking error
   │
   ▼
 anomaly.py ──── thresholds (robot profile) · drift vs baseline · left/right asymmetry
   │             · sampling dropouts · encoder spikes · WARN+ events
   ▼
 agent.py ────── Claude (claude-opus-5-5, adaptive thinking) in a tool loop:
   │               get_log_overview · list_anomalies · get_signal_stats
   │               compare_components · get_events · search_docs · get_component_spec
   │                                                    │
   │                                                    ▼
   │                                              rag.py — BM25 over manual sections
   ▼
 schemas.py ──── structured output → DiagnosticReport (Pydantic-validated)
   │
   ▼
 web UI (server.py + static/index.html) · CLI · Markdown export
```

## Demo workflow

1. Upload a simulated robot log (or pick one of the six samples).
2. Deterministic detectors flag abnormal sensor readings, and the agent reviews them.
3. The agent searches the robot documentation for the components involved.
4. It ranks potential causes against the evidence, including a left-vs-right sibling comparison to separate single-joint faults from system-wide ones.
5. It produces a report with status, evidence, causes, ruled-out explanations, prioritized checks, a next step and doc references.

The web UI streams the agent's investigation live (thinking summaries, every tool call and its result). It also plots the telemetry behind the findings with limit lines and error-event markers.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m robotops simulate       # (re)generate sample logs in ./samples
python -m robotops serve          # http://127.0.0.1:8000
```

### LLM engine: local and free by default

The default engine is a **local LLM** (`qwen3:4b-instruct`) served by [Ollama](https://ollama.com) on your own machine. It runs the same agent design as the Claude engine: a tool-calling investigation over the log and the manual, then a JSON-schema-constrained report validated with Pydantic. Because it runs locally, there's no API account, no network traffic beyond `localhost`, and **no billing**.

```bash
ollama pull qwen3:4b-instruct     # one-time, ~2.5 GB, free
```

Expect roughly 10-15 minutes per diagnosis on a laptop CPU, and much less with a GPU. To try another local model, set `ROBOTOPS_LOCAL_MODEL` to it; it needs to support tool calling (for example `llama3.1:8b`).

Billing safeguards:

- **Local engine:** refuses any Ollama host that isn't this machine, and refuses Ollama `:cloud` models, which run on a paid service.
- **Claude API engine:** locked. It works only when `ROBOTOPS_ENABLE_CLAUDE=1` is set **and** Claude credentials exist. Until then the web option is greyed out, the API returns `403`, and `--engine claude` exits with an error. The lock sits where the API client is created, so no code path gets around it.
- **Rules engine:** no LLM at all. It's instant and serves as a baseline.

Tests verify each of these.

Small local models are weaker agents than frontier models, so the local loop adds scaffolding:

- The anomaly list is seeded into the first message.
- Tool calls written as plain text, and numbers sent as strings, are accepted.
- The model gets a nudge, and then an automatic search, so the manual is always consulted.
- Invalid reports are repaired once.
- Made-up reference ids are dropped.
- A model stuck repeating a failing call is stopped.

### CLI

```bash
python -m robotops anomalies samples/actuator_overheat.jsonl         # detectors only
python -m robotops diagnose  samples/actuator_overheat.jsonl                  # local LLM agent, free (default)
python -m robotops diagnose  samples/encoder_fault.jsonl --engine rules       # rule-based, instant
python -m robotops diagnose  samples/imu_drift.jsonl --json --notes "leaned forward before falling"
python -m robotops diagnose  samples/imu_drift.jsonl --engine claude          # billable, locked by default
python -m robotops search "E-THERM-202 derate"
```

### Tests

```bash
pytest -q
```

The suite covers parsing, every detector against every fault scenario, retrieval relevance, the offline diagnoser against ground truth, tool input validation, and the web API. It also drives the agent loop with a fake Claude client, which checks that tool results return in one message matched by ID, that a refusal is surfaced, that the turn limit doesn't leave tool calls unanswered, and the request shape.

## Sample scenarios

| Sample | Ground truth | Key signature |
|---|---|---|
| `actuator_overheat` | Rising friction in left knee → overheating → derate → gait halt | temp climbs past 70/85 °C, current 2.9× right knee, E-THERM-201/202 → E-CTL-610 |
| `encoder_fault` | Right ankle encoder CRC errors | position dropouts + implausible jumps, E-ENC-310, temp normal |
| `power_brownout` | Low SOC + pack resistance → bus < 40 V → all drives reset | voltage sag at heel strike, every joint loses tracking at the same instant |
| `imu_drift` | Gyro bias drift → false pitch → fall | gyro_bias 0.06 → 1.6 °/s, E-BAL-501, actuators healthy |
| `gain_misconfig` | Left hip Kp set to 310 (default 120) | noisy current 1.7× sibling, `gains_updated` event at t=0 |
| `nominal` | No fault | all within limits |

`samples/ground_truth.json` holds the expected answers, so the samples double as an evaluation set.

## Log formats

**JSONL** (preferred): one object per line, with `t` (seconds) and `src` (component). Numeric fields become signals, and a record with `msg` is an event:

```json
{"t": 12.35, "src": "left_knee", "motor_temp_c": 41.2, "current_a": 6.1, "cmd_pos_rad": 0.71, "act_pos_rad": 0.70}
{"t": 54.35, "src": "left_knee", "level": "ERROR", "code": "E-THERM-202", "msg": "drive derated to 50%"}
```

**CSV** (long format): `timestamp,component,signal,value`.

When a component has both `cmd_pos_rad` and `act_pos_rad`, `tracking_err_rad` is derived automatically.

## Adapting to your robot

- **Limits and components:** `robotops/data/robot_profile.json` (component types, warn/critical limits, sibling pairs).
- **Documentation:** drop `.md`/`.txt` files into `robotops/data/docs/`, or point `ROBOTOPS_DOCS_DIR` at a folder. Sections are split at `##` headings.
- **Local model settings:** `ROBOTOPS_LOCAL_MODEL` (default `qwen3:4b-instruct`), `ROBOTOPS_LOCAL_MAX_TURNS` (8), `ROBOTOPS_LOCAL_NUM_CTX` (16384), `ROBOTOPS_LOCAL_THINK=1` for reasoning mode on models that have it.
- **Claude settings (only if enabled):** `ROBOTOPS_MODEL` (default `claude-opus-5-5`), `ROBOTOPS_EFFORT` (default `high`), `ROBOTOPS_MAX_TURNS` (default 16).

The robot (RB-2 Strider), its manual and the error codes are fictional and exist only for this demo.

## Claude API engine details (locked by default)

- Model `claude-opus-5-5` with adaptive thinking (`display: "summarized"`, so the UI can show reasoning) and `effort: high`.
- A manual tool loop (rather than the SDK tool runner) so each step can be streamed to the UI. Parallel tool calls are answered in a single message, and tool errors come back as `is_error` results the model can recover from.
- The final report uses structured outputs (`output_config.format` with a JSON schema) and is validated with Pydantic.
- Server-side refusal fallback is enabled (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`). A declined request is retried on Anthropic's recommended fallback model, and a refusal of the whole chain is reported cleanly.
- Top-level prompt caching (`cache_control`) keeps the system prompt, tools and growing history cached across loop turns.
