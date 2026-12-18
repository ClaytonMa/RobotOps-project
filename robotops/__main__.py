"""Command-line interface.

    python -m robotops simulate [--out samples]
    python -m robotops anomalies samples/actuator_overheat.jsonl
    python -m robotops diagnose samples/actuator_overheat.jsonl [--engine local|rules|claude] [--notes "..."] [--json]

Engines: local (default) = LLM agent on a local Ollama model, free; rules = rule-based, free;
claude = Claude API, billable, locked unless ROBOTOPS_ENABLE_CLAUDE=1.
    python -m robotops search "knee overheating friction"
    python -m robotops serve [--port 8000]
"""

from __future__ import annotations

import argparse
import json
import sys


def _print_event(ev: dict) -> None:
    kind = ev["type"]
    if kind == "status":
        print(f"[{ev['t']:6.1f}s] -- {ev['text']}", file=sys.stderr)
    elif kind == "thinking":
        print(f"[{ev['t']:6.1f}s] thinking: {ev['text'][:300]}", file=sys.stderr)
    elif kind == "text":
        print(f"[{ev['t']:6.1f}s] agent: {ev['text'][:400]}", file=sys.stderr)
    elif kind == "tool_call":
        print(f"[{ev['t']:6.1f}s] -> {ev['name']}({json.dumps(ev['input'])[:160]})", file=sys.stderr)
    elif kind == "tool_result" and ev.get("is_error"):
        print(f"[{ev['t']:6.1f}s]    ! {ev['preview'][:200]}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="robotops", description="RobotOps AI — robot troubleshooting agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="Write simulated fault logs")
    s.add_argument("--out", default="samples")

    a = sub.add_parser("anomalies", help="Run deterministic anomaly detection only")
    a.add_argument("log")

    d = sub.add_parser("diagnose", help="Diagnose a log with the agent")
    d.add_argument("log")
    d.add_argument("--engine", choices=["local", "rules", "claude"], default="local",
                   help="local: LLM agent on this machine via Ollama (free, default); rules: rule-based (free); "
                        "claude: Claude API (billable, needs ROBOTOPS_ENABLE_CLAUDE=1)")
    d.add_argument("--claude", action="store_const", const="claude", dest="engine", help=argparse.SUPPRESS)
    d.add_argument("--offline", action="store_const", const="rules", dest="engine", help=argparse.SUPPRESS)
    d.add_argument("--notes", help="Operator notes about the test")
    d.add_argument("--json", action="store_true", help="Print the report as JSON")

    q = sub.add_parser("search", help="Search the robot documentation")
    q.add_argument("query")

    v = sub.add_parser("serve", help="Run the web platform")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)

    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # reports contain non-ASCII (degC, middots) on Windows consoles
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    if args.cmd == "simulate":
        from .simulate import write_all

        for path in write_all(args.out):
            print(path)
        return 0

    if args.cmd == "search":
        from .rag import DocIndex

        for chunk, score in DocIndex.from_dir().search(args.query, 5):
            print(f"{score:6.2f}  {chunk.id}\n        {chunk.text[:160].replace(chr(10), ' ')}...")
        return 0

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("robotops.server:app", host=args.host, port=args.port)
        return 0

    from .telemetry import TelemetryLog

    try:
        log = TelemetryLog.from_path(args.log)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.cmd == "anomalies":
        from .anomaly import detect_anomalies, overall_status

        an = detect_anomalies(log)
        print(f"{log.name}: {overall_status(an)} ({len(an)} anomalies)")
        for x in an:
            print(f"  {x.id} {x.severity:8} {x.kind:9} {x.description}")
        return 0

    from .report import to_markdown

    if args.engine == "rules":
        from .heuristic import diagnose_offline

        report, meta = diagnose_offline(log), {"model": "offline rule-based"}
    elif args.engine == "local":
        from .agent import AgentError
        from .llm_local import LocalLLMAgent

        try:
            res = LocalLLMAgent().diagnose(log, notes=args.notes, on_event=_print_event)
        except AgentError as e:
            print(f"error: {e}\n(or use --engine rules for the rule-based diagnoser)", file=sys.stderr)
            return 3
        report, meta = res.report, {"model": res.model}
        print(f"-- {res.tool_calls} tool calls, {res.seconds}s, local tokens: "
              f"{res.usage['input_tokens']} in / {res.usage['output_tokens']} out (free)", file=sys.stderr)
    else:
        import anthropic

        from .agent import AgentError, RobotOpsAgent

        try:
            res = RobotOpsAgent().diagnose(log, notes=args.notes, on_event=_print_event)
        except anthropic.AuthenticationError:
            print("error: Claude rejected the credentials. Run `ant auth login` again or check "
                  "ANTHROPIC_API_KEY (or use the free --engine local).", file=sys.stderr)
            return 3
        except (AgentError, anthropic.AnthropicError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 3
        report, meta = res.report, {"model": res.model}
        print(f"-- {res.tool_calls} tool calls, {res.seconds}s, tokens: {res.usage}", file=sys.stderr)

    print(report.model_dump_json(indent=2) if args.json else to_markdown(report, log.name, meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
