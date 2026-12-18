import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from robotops.agent import FALLBACK_BETA, AgentError, RobotOpsAgent
from robotops.anomaly import detect_anomalies, overall_status
from robotops.heuristic import diagnose_offline
from robotops.rag import DocIndex
from robotops.report import to_markdown
from robotops.schemas import REPORT_JSON_SCHEMA, DiagnosticReport
from robotops.simulate import SCENARIOS, simulate
from robotops.telemetry import TelemetryLog
from robotops.tools import TOOL_DEFINITIONS, ToolBox


def _log(scenario: str) -> TelemetryLog:
    text = "\n".join(json.dumps(r) for r in simulate(scenario))
    return TelemetryLog.from_text(text, name=f"{scenario}.jsonl")


@pytest.fixture(scope="module")
def index():
    return DocIndex.from_dir()


# ---------------------------------------------------------------- telemetry
def test_csv_long_format_and_derived_tracking_error():
    csv = "timestamp,component,signal,value\n" + "\n".join(
        f"{t/10},left_knee,{sig},{val}"
        for t in range(30)
        for sig, val in (("cmd_pos_rad", 0.5), ("act_pos_rad", 0.5 - (0.2 if t > 20 else 0.0)), ("motor_temp_c", 40))
    )
    log = TelemetryLog.from_text(csv)
    err = log.get("left_knee", "tracking_err_rad")
    assert len(err) == 30 and max(err.v) == pytest.approx(0.2)
    kinds = {(a.kind, a.signal) for a in detect_anomalies(log)}
    assert ("threshold", "tracking_err_rad") in kinds


def test_bad_logs_raise_clear_errors():
    with pytest.raises(ValueError, match="empty"):
        TelemetryLog.from_text("   ")
    with pytest.raises(ValueError, match="Line 2"):
        TelemetryLog.from_text('{"t":0,"src":"x","a":1}\n{oops')
    with pytest.raises(ValueError, match="header"):
        TelemetryLog.from_text("a,b,c\n1,2,3")


# ---------------------------------------------------------------- detection
EXPECTED = {
    "actuator_overheat": ("left_knee", "motor_temp_c"),
    "encoder_fault": ("right_ankle", "act_pos_rad"),
    "power_brownout": ("battery", "bus_voltage_v"),
    "imu_drift": ("imu", "gyro_bias_dps"),
    "gain_misconfig": ("left_hip", "current_a"),
}


@pytest.mark.parametrize("scenario", list(EXPECTED))
def test_detectors_flag_the_faulty_component(scenario):
    comp, sig = EXPECTED[scenario]
    an = detect_anomalies(_log(scenario))
    assert overall_status(an) in ("warning", "critical")
    assert any(a.component == comp and a.signal == sig and a.severity != "info" for a in an), [
        a.description for a in an
    ]


def test_nominal_log_is_clean():
    an = detect_anomalies(_log("nominal"))
    assert overall_status(an) == "ok"


# ---------------------------------------------------------------- retrieval
@pytest.mark.parametrize(
    "query,doc",
    [
        ("actuator overheating causes", "thermal_management"),
        ("E-ENC-310 encoder CRC", "encoder_faults"),
        ("bus voltage undervoltage brownout", "power_system"),
        ("gyro bias drift pitch", "imu_and_balance"),
        ("Kp too high oscillation", "controller_tuning"),
    ],
)
def test_search_finds_relevant_doc(index, query, doc):
    assert doc in [c.doc for c, _ in index.search(query, 2)]


# ---------------------------------------------------------------- offline diagnoser
@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_offline_diagnosis_matches_ground_truth(index, scenario):
    r = diagnose_offline(_log(scenario), index)
    truth = SCENARIOS[scenario]["component"]
    if truth is None:
        assert r.status == "ok"
    else:
        assert truth in r.affected_components
        assert r.references and r.recommended_checks
    assert "# Robot diagnostic report" in to_markdown(r)


# ---------------------------------------------------------------- tools
def test_tools_run_and_validate_input(index):
    tb = ToolBox(_log("actuator_overheat"), index)
    out, err = tb.run("get_signal_stats", {"component": "left_knee", "signal": "motor_temp_c", "start_s": 40, "end_s": None})
    assert not err and json.loads(out)["stats"]["max"] > 85
    out, err = tb.run("compare_components", {"signal": "current_a", "components": ["left_knee", "right_knee"]})
    d = json.loads(out)["by_component"]
    assert d["left_knee"]["mean"] > d["right_knee"]["mean"]
    assert tb.run("get_signal_stats", {"component": "left_knee", "signal": "nope"})[1] is True
    assert tb.run("search_docs", {"query": "x", "top_k": 99})[1] is True
    assert tb.run("no_such_tool", {})[1] is True
    names = {t["name"] for t in TOOL_DEFINITIONS}
    assert names == set(tb._handlers)


def test_report_schema_is_strict_everywhere():
    def walk(s):
        if s.get("type") == "object":
            assert s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])
            for v in s["properties"].values():
                walk(v)
        if s.get("type") == "array":
            walk(s["items"])

    walk(REPORT_JSON_SCHEMA)


# ---------------------------------------------------------------- agent loop (fake client)
REPORT = {
    "status": "critical", "detected_issue": "Left knee actuator overheating.", "affected_components": ["left_knee"],
    "confidence": "high", "summary": "s", "evidence": [{"observation": "temp 85.9 degC", "source": "left_knee.motor_temp_c"}],
    "potential_causes": [{"cause": "Mechanical resistance", "likelihood": "high", "rationale": "r"}],
    "ruled_out": [], "recommended_checks": [{"action": "Back-drive joint", "rationale": "r", "priority": "immediate"}],
    "next_step": "Inspect the joint.", "references": ["thermal_management#common-causes-of-overheating"],
}


class FakeMessages:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def create(self, **kw):
        self.calls.append({**kw, "messages": list(kw["messages"])})  # snapshot: the agent keeps appending
        return self.script.pop(0)


def _resp(stop, *blocks):
    return NS(stop_reason=stop, content=list(blocks), model="claude-opus-5-5", stop_details=None,
              usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0))


def _client(script):
    fm = FakeMessages(script)
    return NS(beta=NS(messages=fm)), fm


def test_agent_loop_executes_tools_and_returns_structured_report(index):
    client, fm = _client([
        _resp("tool_use",
              NS(type="thinking", thinking="Start with the anomaly list."),
              NS(type="tool_use", id="tu1", name="list_anomalies", input={"min_severity": "critical"}),
              NS(type="tool_use", id="tu2", name="search_docs", input={"query": "overheating"})),
        _resp("end_turn", NS(type="text", text="Left knee overheated due to friction.")),
        _resp("end_turn", NS(type="text", text=json.dumps(REPORT))),
    ])
    events = []
    res = RobotOpsAgent(client=client, index=index).diagnose(_log("actuator_overheat"), on_event=events.append)

    assert isinstance(res.report, DiagnosticReport) and res.report.affected_components == ["left_knee"]
    assert res.tool_calls == 2
    # both tool results returned in ONE user message, matched by id
    results = fm.calls[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["tu1", "tu2"]
    assert json.loads(results[0]["content"])["count"] > 0
    # request shape
    first, last = fm.calls[0], fm.calls[-1]
    assert first["model"] == "claude-opus-5-5" and first["thinking"]["type"] == "adaptive"
    assert first["betas"] == [FALLBACK_BETA] and first["fallbacks"] == "default"
    assert last["output_config"]["format"]["schema"] is REPORT_JSON_SCHEMA
    assert last["tool_choice"] == {"type": "none"}
    assert {e["type"] for e in events} >= {"thinking", "tool_call", "tool_result", "report"}


def test_agent_surfaces_refusal(index):
    client, _ = _client([_resp("refusal")])
    with pytest.raises(AgentError, match="declined"):
        RobotOpsAgent(client=client, index=index).diagnose(_log("nominal"))


def test_agent_turn_limit_answers_pending_tool_calls(index):
    loop = [_resp("tool_use", NS(type="tool_use", id=f"t{i}", name="get_log_overview", input={})) for i in range(2)]
    client, fm = _client(loop + [_resp("end_turn", NS(type="text", text=json.dumps(REPORT)))])
    res = RobotOpsAgent(client=client, index=index, max_turns=2).diagnose(_log("nominal"))
    assert res.report.status == "critical"
    msgs = fm.calls[-1]["messages"]
    # every tool_use has a matching tool_result before the report request
    assert msgs[-2]["content"][0]["tool_use_id"] == "t1" and msgs[-1]["role"] == "user"


# ---------------------------------------------------------------- web API
def test_server_offline_job(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import robotops.server as srv
    from robotops.simulate import write_all

    monkeypatch.setattr(srv, "JOBS_DIR", Path(tmp_path) / "jobs")
    write_all(tmp_path)
    monkeypatch.setattr(srv, "SAMPLES_DIR", Path(tmp_path))
    c = TestClient(srv.app)
    assert any(s["name"] == "encoder_fault.jsonl" for s in c.get("/api/samples").json())
    job_id = c.post("/api/jobs", data={"sample": "encoder_fault.jsonl", "mode": "offline"}).json()["job_id"]
    import time

    for _ in range(50):
        job = c.get(f"/api/jobs/{job_id}").json()
        if job["status"] != "running":
            break
        time.sleep(0.1)
    assert job["status"] == "done", job["error"]
    assert "right_ankle" in job["report"]["affected_components"]
    assert job["charts"] and c.get(f"/api/jobs/{job_id}/report.md").status_code == 200
    assert c.post("/api/jobs", data={"sample": "../secrets.jsonl"}).status_code == 404
    # finished jobs persist across a restart
    srv.JOBS.clear()
    assert c.get(f"/api/jobs/{job_id}").json()["status"] == "done"
    assert c.get("/api/jobs/..%2Fx").status_code == 404
    bad = c.post("/api/jobs", files={"file": ("x.jsonl", b"{bad json")}, data={"mode": "offline"})
    assert bad.status_code == 400


# ---------------------------------------------------------------- billing lock
@pytest.fixture
def no_real_client(monkeypatch):
    """Fail loudly if anything tries to construct a real (billable) Anthropic client."""
    import anthropic

    monkeypatch.delenv("ROBOTOPS_ENABLE_CLAUDE", raising=False)

    def boom(*a, **k):
        raise AssertionError("a real Anthropic client was constructed")

    monkeypatch.setattr(anthropic, "Anthropic", boom)


def test_agent_refuses_without_explicit_enable(no_real_client, index):
    with pytest.raises(AgentError, match="disabled"):
        RobotOpsAgent(index=index)


@pytest.mark.parametrize("value", ["", "0", "true", "yes"])
def test_only_exact_1_enables(monkeypatch, value):
    from robotops.agent import claude_enabled

    monkeypatch.setenv("ROBOTOPS_ENABLE_CLAUDE", value)
    assert claude_enabled() is False


def test_cli_rules_engine_and_blocks_claude(no_real_client, capsys):
    from robotops.__main__ import main

    log = Path(__file__).resolve().parent.parent / "samples" / "actuator_overheat.jsonl"
    if not log.exists():
        pytest.skip("samples not generated")
    assert main(["diagnose", str(log), "--engine", "rules"]) == 0
    assert "offline rule-based" in capsys.readouterr().out
    assert main(["diagnose", str(log), "--claude"]) == 3
    assert "disabled" in capsys.readouterr().err


def test_server_blocks_agent_mode(no_real_client, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import robotops.server as srv
    from robotops.simulate import write_all

    write_all(tmp_path)
    monkeypatch.setattr(srv, "SAMPLES_DIR", Path(tmp_path))
    monkeypatch.setattr(srv, "JOBS_DIR", Path(tmp_path) / "jobs")
    c = TestClient(srv.app)
    assert c.get("/api/config").json()["claude_enabled"] is False
    r = c.post("/api/jobs", data={"sample": "nominal.jsonl", "mode": "agent"})
    assert r.status_code == 403 and "disabled" in r.json()["detail"]
    assert c.post("/api/jobs", data={"sample": "nominal.jsonl", "mode": "offline"}).status_code == 200


# ---------------------------------------------------------------- local LLM agent (fake Ollama server)
import httpx  # noqa: E402

from robotops.llm_local import LocalLLMAgent, assert_local  # noqa: E402


@pytest.mark.parametrize("host,model", [
    ("http://api.example.com:11434", "qwen3:4b"),
    ("http://192.168.1.20:11434", "qwen3:4b"),
    ("http://127.0.0.1:11434", "gpt-oss:120b-cloud"),
])
def test_local_agent_refuses_remote_or_cloud(host, model):
    with pytest.raises(AgentError, match="Refusing"):
        assert_local(host, model)


def _fake_ollama(script):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        return httpx.Response(200, json=script.pop(0))

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def _omsg(content="", tool_calls=None):
    m = {"role": "assistant", "content": content}
    if tool_calls:
        m["tool_calls"] = tool_calls
    return {"message": m, "prompt_eval_count": 100, "eval_count": 20, "done": True}


def test_local_agent_loop_with_string_args_and_text_tool_calls(index):
    http, calls = _fake_ollama([
        # string-typed numbers, like small models send
        _omsg(tool_calls=[{"function": {"name": "get_signal_stats", "arguments": {
            "component": "left_knee", "signal": "motor_temp_c", "start_s": "40", "end_s": "null"}}}]),
        # tool call written as plain text JSON instead of the tool channel
        _omsg('{"name": "search_docs", "arguments": {"query": "actuator overheating"}}'),
        _omsg("Left knee overheated from joint friction."),
        _omsg(json.dumps({**REPORT, "references": ["thermal_management#common-causes-of-overheating", "made_up#x"]})),
    ])
    events = []
    res = LocalLLMAgent(index=index, http=http).diagnose(_log("actuator_overheat"), on_event=events.append)
    assert res.tool_calls == 2 and res.usage["input_tokens"] == 400
    tool_msgs = [m for m in calls[2]["messages"] if m["role"] == "tool"]
    assert json.loads(tool_msgs[0]["content"])["stats"]["max"] > 85  # string args were accepted
    assert "results" in json.loads(tool_msgs[1]["content"])  # recovered text tool call ran
    assert res.report.references == ["thermal_management#common-causes-of-overheating"]  # invented id dropped
    assert calls[-1]["format"] == REPORT_JSON_SCHEMA and "tools" not in calls[-1]
    assert all(c["model"] for c in calls)


def test_local_agent_always_retrieves_docs(index):
    # model never calls search_docs: it gets one nudge, then retrieval runs automatically
    http, calls = _fake_ollama([_omsg("Done."), _omsg("Still done."), _omsg(json.dumps(REPORT))])
    events = []
    LocalLLMAgent(index=index, http=http).diagnose(_log("actuator_overheat"), on_event=events.append)
    assert any(e["type"] == "tool_call" and e["name"] == "search_docs" for e in events)
    final_msgs = calls[-1]["messages"]
    assert any("service manual" in (m.get("content") or "") for m in final_msgs if m["role"] == "user")


def test_local_agent_repairs_invalid_report_once(index):
    http, _ = _fake_ollama([
        _omsg(tool_calls=[{"function": {"name": "search_docs", "arguments": {"query": "x"}}}]),
        _omsg("done"), _omsg('{"status": "broken"}'), _omsg(json.dumps(REPORT)),
    ])
    assert LocalLLMAgent(index=index, http=http).diagnose(_log("nominal")).report.status == "critical"


def test_local_agent_stops_repeated_bad_calls(index):
    bad = _omsg(tool_calls=[{"function": {"name": "get_signal_stats", "arguments": {"q": "x"}}}])
    http, calls = _fake_ollama([bad, bad, bad, _omsg(json.dumps(REPORT))])
    LocalLLMAgent(index=index, http=http, max_turns=8).diagnose(_log("nominal"))
    assert len(calls) == 4  # 3 failing turns, then straight to (auto-retrieval +) report
