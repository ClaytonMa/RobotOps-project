"""Build the RobotOps demo video from real screenshots of a recorded run.

usage: python build.py <job_id> <out.mp4>
"""
import json
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
FR = HERE / "frames2"
CLIPS = HERE / "clips"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
APP = "http://127.0.0.1:8000/"
W, APP_H, CAP_H = 1440, 828, 72
FPS = 25


def chrome_shot(url: str, out: Path, h: int, budget: int = 6000, prof: str = "p"):
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={HERE / ('prof_' + prof)}",
                    "--hide-scrollbars", f"--window-size={W},{h}", f"--virtual-time-budget={budget}",
                    f"--screenshot={out}", url], capture_output=True, timeout=180)
    assert out.exists(), f"screenshot failed: {url}"


def caption(out: Path, txt: str, step: str = "", sub: str = ""):
    q = urllib.parse.urlencode({"txt": txt, "step": step, "sub": sub})
    chrome_shot((HERE / "caption.html").as_uri() + "?" + q, out, CAP_H, budget=500, prof="cap")


def ff(*args):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)


ENC = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), "-preset", "medium", "-crf", "20"]


def still_clip(out: Path, img: Path, secs: float, cap: Path | None = None):
    fade = f"fade=t=in:st=0:d=0.4,fade=t=out:st={secs - 0.4}:d=0.4"
    if cap:
        ff("-loop", "1", "-i", str(cap), "-loop", "1", "-i", str(img), "-t", str(secs),
           "-filter_complex", f"[0][1]vstack,scale={W}:{APP_H + CAP_H},{fade}", *ENC, str(out))
    else:
        ff("-loop", "1", "-i", str(img), "-t", str(secs), "-vf", f"scale={W}:{APP_H + CAP_H},{fade}", *ENC, str(out))


def pan_clip(out: Path, tall: Path, tall_h: int, secs: float, cap: Path):
    # hold 2s at top, scroll smoothly to the bottom, hold 2s
    travel = tall_h - APP_H
    y = f"'min({travel},max(0,(t-2)/({secs}-4)*{travel}))'"
    ff("-loop", "1", "-i", str(cap), "-loop", "1", "-i", str(tall), "-t", str(secs),
       "-filter_complex", f"[1]crop={W}:{APP_H}:0:{y}[v];[0][v]vstack,"
       f"fade=t=in:st=0:d=0.4,fade=t=out:st={secs - 0.4}:d=0.4", *ENC, str(out))


def mmss(s: float) -> str:
    return f"{int(s) // 60:02d}:{int(s) % 60:02d}"


def main(job_id: str, out_path: str):
    FR.mkdir(exist_ok=True)
    CLIPS.mkdir(exist_ok=True)
    job = json.load(urllib.request.urlopen(f"{APP}api/jobs/{job_id}"))
    ev, st = job["events"], job["stats"]
    clips = []

    def add(name, fn, *a):
        p = CLIPS / f"{len(clips):02d}_{name}.mp4"
        fn(p, *a)
        clips.append(p)
        print("clip", p.name, flush=True)

    # 2. start page
    img, cap = FR / "start.png", FR / "cap_start.png"
    chrome_shot(f"{APP}#sample=encoder_fault.jsonl", img, APP_H)
    caption(cap, "Pick a sample log (or upload your own), keep Local LLM selected, click Run", "1",
            "Claude API locked: $0")
    add("start", still_clip, img, 12, cap)

    # 3. replay of the real recorded investigation, step by step
    calls_upto = lambda n: sum(1 for e in ev[:n] if e["type"] == "tool_call")  # noqa: E731
    # a frame after each completed step (never between a tool call and its result), at most 12
    ends = [n for n in range(1, len(ev) + 1) if ev[n - 1]["type"] != "tool_call"]
    if len(ends) > 12:
        keep = {round(i * (len(ends) - 1) / 11) for i in range(12)}
        ends = [e for i, e in enumerate(ends) if i in keep]
    checkpoints = ends
    for n in checkpoints:
        img, cap = FR / f"replay_{n:02d}.png", FR / f"cap_replay_{n:02d}.png"
        chrome_shot(f"{APP}#job={job_id}&upto={n}", img, APP_H)
        last = ev[n - 1]
        if last["type"] == "status" and "report" in last["text"].lower():
            txt, step = "Agent writes the structured report (JSON schema, validated)", "5"
        elif last["type"] == "text":
            txt, step = "Agent concludes: right ankle encoder fault", "4"
        elif last.get("name") == "search_docs":
            txt, step = "Agent searches the robot's service manual", "3"
        else:
            txt, step = "Local LLM agent investigates the telemetry with tools", "2"
        caption(cap, txt, step, f"real time {mmss(last['t'])} · {calls_upto(n)} tool calls · sped up")
        add(f"replay{n}", still_clip, img, round(70 / len(checkpoints), 2), cap)

    # 4. finished report: top, then scroll through report, charts and anomaly table
    img, cap = FR / "report_top.png", FR / "cap_report.png"
    chrome_shot(f"{APP}#job={job_id}", img, APP_H)
    u = st["usage"]
    caption(cap, "Diagnostic report: issue, evidence, causes, checks, references", "5",
            f"done in {mmss(st['seconds'])} · {u['input_tokens'] + u['output_tokens']:,} tokens · $0")
    add("report_top", still_clip, img, 10, cap)
    tall_h = 3000
    tall = FR / "report_tall.png"
    chrome_shot(f"{APP}#job={job_id}", tall, tall_h, budget=8000)
    cap2 = FR / "cap_scroll.png"
    caption(cap2, "Evidence, ranked causes, recommended checks, and the telemetry behind them", "5",
            "qwen3:4b-instruct · on this laptop")
    add("scroll", pan_clip, tall, tall_h, 28, cap2)

    lst = CLIPS / "list.txt"
    lst.write_text("".join(f"file '{c.as_posix()}'\n" for c in clips), encoding="utf-8")
    ff("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", out_path)
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
