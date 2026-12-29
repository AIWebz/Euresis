"""Always-on discovery: one process that keeps every Euresis engine running, online or offline.

    python -m euresis daemon                      # run forever
    python -m euresis daemon --hours 1.75         # one time-boxed run (for schedulers / cloud sessions)
    python -m euresis daemon --git-push           # commit and push results after every slice

Each cycle runs, in turn, for a time slice:
  1. data feeds        — published datasets from Zenodo / Figshare when online; datasets on disk when offline
  2. physics + economics — two-variable proved bounds (uses the local 14B model if installed)
  3. music + games     — proofs by exhaustion across tunings; octal games by the Guy–Smith theorem
Everything is saved after each slice, so the daemon can be stopped and restarted at any time
(create data/STOP to stop it after the current slice).

To keep it running on your own computer:
  Linux/macOS:  nohup python -m euresis daemon --git-push > euresis.log 2>&1 &
  or a cron entry / systemd service that runs `python -m euresis daemon --hours 1` every hour.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from .registry import ROOT

STOP = ROOT / "data" / "STOP"


def _git_push(log):
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
    for _ in range(3):
        if run("add", "-A").returncode == 0:
            break
        (ROOT / ".git" / "index.lock").unlink(missing_ok=True)
        time.sleep(2)
    if run("diff", "--cached", "--quiet").returncode == 0:
        return
    run("commit", "-q", "-m", "Euresis daemon: discovery progress")
    for i in range(4):
        # another shift may have pushed meanwhile: replay our commit on top (state files: keep ours)
        run("pull", "-q", "--rebase", "-X", "theirs")
        if run("push", "-q").returncode == 0:
            log("  results committed and pushed")
            return
        time.sleep(2 ** (i + 1))
    log("  push failed (offline?) — results are committed locally")


def _rotation(n: int = 4) -> int:
    """Which stage this run starts with; advances by one per run (kept in data/daemon_rotation)."""
    f = ROOT / "data" / "daemon_rotation"
    try:
        r = (int(f.read_text().strip()) + 1) % n
    except (OSError, ValueError):
        r = 0
    try:
        f.write_text(str(r))
    except OSError:
        pass
    return r


def _stage_in_child(call: str, minutes: float, log=print):
    """Run one stage in a fresh process (call is e.g. "physics_discover2.run"). Stages that load datasets or JAX
    keep several GB that Python never returns, which left too little memory for the 14B model; a child process
    frees everything when it exits, so the daemon itself stays small. If the physics child is killed (e.g. out of
    memory while loading the 14B), the daemon carries on and the 14B is marked down for the self-tuning."""
    mod, fn = call.split(".")
    r = subprocess.run([sys.executable, "-u", "-c", f"from euresis import {mod}; {mod}.{fn}(minutes={minutes})"],
                       cwd=ROOT, timeout=minutes * 60 + 1200)
    if r.returncode != 0:
        if mod == "physics_discover2" and r.returncode < 0:
            from . import self_tune
            from .physics_discover2 import LOG
            starts = [ln for ln in LOG.read_text().splitlines() if "segment start" in ln] if LOG.exists() else []
            if starts and "14B" in starts[-1]:
                self_tune.reward_rate("physics.model", "14b", 0, minutes)
                f = ROOT / "data" / "14b_oom_count"
                n = (int(f.read_text()) if f.exists() else 0) + 1
                f.write_text(str(n))
                log(f"  physics process was killed while using the 14B model (likely out of memory; {n} so far) — "
                    f"14B marked down{'; it will not be chosen again (delete data/14b_oom_count to retry)' if n >= 2 else ''}")
        raise RuntimeError(f"{call} process exited with code {r.returncode}")


def _ensure_brain_training(log=print):
    """Keep Euresis-Brain (its own language model) training in the background at the lowest CPU priority, so it
    learns whenever discovery leaves the processor idle. Skipped until its corpus is built, or while
    data/brain/pause exists."""
    from .lm.brain_net import DATA_DIR, PAUSE
    pid_file = DATA_DIR / "train.pid"
    if not (DATA_DIR / "train.bin").exists() or PAUSE.exists():
        return
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text())
            if "brain" in Path(f"/proc/{pid}/cmdline").read_text():
                return                                   # already training
        except (OSError, ValueError):
            pass
    out = open(DATA_DIR / "train.log", "a")
    p = subprocess.Popen(["nice", "-n", "19", sys.executable, "-u", "-m", "euresis", "brain", "supervise"], cwd=ROOT,
                         stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    pid_file.write_text(str(p.pid))
    log(f"  Euresis-Brain training supervisor (re)started in the background (pid {p.pid})")


def run(hours: float | None = None, slice_minutes: float = 30, git_push: bool = False, focus: str | None = None,
        log=print):
    from . import datafeeds, local_llm, rank
    # speed: the stages send short prompts, so a small context and no prompt disk cache are much faster on this CPU
    # (measured: ~17-20 s per model call instead of 80-140 s); the chat keeps its own large context
    os.environ.setdefault("EURESIS_LOCAL_CTX", "4096")
    os.environ.setdefault("EURESIS_NO_PROMPT_CACHE", "1")
    t_end = time.time() + hours * 3600 if hours else None
    cycle = 0
    log(f"Euresis daemon started ({'forever' if not hours else f'{hours} h'}; slices of {slice_minutes:.0f} min; "
        + (f"focus: {focus}; " if focus else "")
        + f"local model {'available' if local_llm.available() else 'not installed'})")
    while True:
        cycle += 1
        stages = [("data feeds", lambda m: _stage_in_child("datafeeds.run", m, log)),
                  ("physics + economics", lambda m: _stage_in_child("physics_discover2.run", m, log)),
                  ("AI research", lambda m: _stage_in_child("ml_research.run", m, log)),
                  ("music + games", lambda m: _stage_in_child("subjects.run_segment", m, log))]
        if focus == "dark-matter":                   # one task: every slice goes to the dark-matter mystery
            stages = [("dark matter", lambda m: _stage_in_child("dark_matter.run", m, log))]
        if cycle == 1:
            rot = _rotation(len(stages)) if len(stages) > 1 else 0   # each run starts at the next stage
        for name, step in stages[rot:] + stages[:rot]:
            if STOP.exists():
                log("STOP file found — daemon stopping")
                return
            left = (t_end - time.time()) / 60 if t_end else slice_minutes
            if left < 1:
                log("time budget used — daemon stopping")
                return
            m = min(slice_minutes, left)
            log(f"== cycle {cycle}: {name} ({m:.0f} min, {'online' if datafeeds.online() else 'offline'})")
            try:
                _ensure_brain_training(log)
            except Exception as e:
                log(f"  Euresis-Brain training could not start: {type(e).__name__}: {e}")
            try:
                step(m)
            except Exception as e:                       # one engine failing must not stop discovery
                log(f"  {name} failed: {type(e).__name__}: {e}")
            try:                                         # lead every report with the results that matter
                rank.write(log=log)
            except Exception as e:
                log(f"  ranking failed: {type(e).__name__}: {e}")
            try:                                         # keep the published chat's results current
                from .chat import export_site
                export_site(log=log)
            except Exception as e:
                log(f"  website update failed: {type(e).__name__}: {e}")
            if git_push:
                _git_push(log)
