"""GPU job scheduler for projects/*/jobs.json (the queue contract in projects/README.md).

Runs ONE job at a time from ~/mechinterp, each under scripts/capped.sh <cpu_gb> <gpu_gb>:
  download jobs -> smoke jobs (all projects) -> main jobs (by project priority) -> followup (opt-in).
A job is skipped if its done_marker exists; it succeeds iff exit 0 AND the done_marker exists.
A failed job marks its dependents as blocked; the queue carries on with everything else.

Safety: waits for --wait-for files (e.g. results/queue4.done) before starting; before each job waits
until MemAvailable >= cpu_gb + gpu_gb + headroom; kills a job (whole process group) after
max(1, timeout_factor * est_hours) hours. Touch projects/_infra/STOP to stop after the current job.

usage:
  python projects/_infra/scheduler.py --dry-run [--stages smoke,main] [--projects q01,q05]
  python projects/_infra/scheduler.py --stages smoke --wait-for results/queue4.done
"""
import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("JSPACE_SCHED_ROOT", Path.home() / "mechinterp"))
INFRA = ROOT / "projects" / "_infra"
STATUS = INFRA / "queue.status"
STATE = INFRA / "queue_state.json"
STOP = INFRA / "STOP"
STAGE_ORDER = ["download", "smoke", "main", "followup"]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(STATUS, "a") as f:
        f.write(line + "\n")


def mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return 0.0


def load_jobs(projects_filter):
    jobs = []
    for path in sorted(glob.glob(str(ROOT / "projects" / "q*" / "jobs.json"))):
        proj = Path(path).parent.name
        if projects_filter and not any(proj.startswith(p) for p in projects_filter):
            continue
        spec = json.load(open(path))
        for i, j in enumerate(spec["jobs"]):
            j = dict(j, project=proj, _order=i)
            jobs.append(j)
    return jobs


def plan(jobs, stages):
    """Topological order: stage, then project priority (directory name = qNN), then file order."""
    sel = [j for j in jobs if j["stage"] in stages]
    by_id = {j["id"]: j for j in jobs}
    rank = {s: i for i, s in enumerate(STAGE_ORDER)}
    prio_file = INFRA / "priority.json"
    order = json.load(open(prio_file))["order"] if prio_file.exists() else []
    prio = {p: i for i, p in enumerate(order)}
    sel.sort(key=lambda j: (rank[j["stage"]], prio.get(j["project"], len(order)), j["project"], j["_order"]))
    ordered, placed = [], set()
    pending = list(sel)
    while pending:
        progress = False
        for j in list(pending):
            deps = [d for d in j["depends_on"] if not d.startswith("external:")]
            # a dependency outside the selection is acceptable only if it is already done
            ok = all(d in placed or (d in by_id and done(by_id[d])) for d in deps)
            if ok:
                ordered.append(j); placed.add(j["id"]); pending.remove(j); progress = True
                break
        if not progress:
            for j in pending:
                j["_blocked"] = "unsatisfiable dependency"
                ordered.append(j)
            break
    return ordered


def done(j):
    return (ROOT / j["done_marker"]).exists()


def external_ready(j):
    for d in j["depends_on"]:
        if d.startswith("external:") and not (ROOT / d[len("external:"):]).exists():
            return False
    return True


def run_job(j, args):
    logdir = ROOT / "projects" / j["project"] / "results" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    logf = logdir / f"{j['id']}.log"
    need = j["cpu_gb"] + j["gpu_gb"] + args.headroom_gb
    waited = 0
    while mem_available_gb() < need:
        if waited == 0:
            log(f"  waiting for memory: need {need:.0f} GB, have {mem_available_gb():.0f} GB")
        if STOP.exists() or waited > args.max_mem_wait_h * 3600:
            return "memory-timeout"
        time.sleep(60); waited += 60
    inner = ("set +u; source .env; source .venv/bin/activate; "
             f"export PYTHONPATH=\"$PYTHONPATH:{ROOT}\" TOKENIZERS_PARALLELISM=false; exec {j['cmd']}")
    cmd = ["scripts/capped.sh", str(j["cpu_gb"]), str(j["gpu_gb"]), "bash", "-c", inner]
    timeout = max(1.0, args.timeout_factor * j["est_hours"]) * 3600
    t0 = time.time()
    with open(logf, "a") as out:
        out.write(f"\n===== {time.ctime()} {j['id']}: {j['cmd']}\n"); out.flush()
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM); time.sleep(30)
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            return f"timeout after {(time.time() - t0) / 3600:.1f} h"
    hours = (time.time() - t0) / 3600
    if rc == 0 and done(j):
        return f"ok ({hours:.2f} h)"
    return f"failed rc={rc}{'' if done(j) else ', no done_marker'} ({hours:.2f} h); see {logf.relative_to(ROOT)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="smoke", help="comma list of download,smoke,main,followup")
    ap.add_argument("--projects", default="", help="comma list of prefixes, e.g. q01,q05")
    ap.add_argument("--wait-for", default="", help="comma list of files (relative to ~/mechinterp) to wait for")
    ap.add_argument("--headroom-gb", type=float, default=8)
    ap.add_argument("--timeout-factor", type=float, default=3.0)
    ap.add_argument("--max-mem-wait-h", type=float, default=6)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    stages = [s for s in args.stages.split(",") if s]
    jobs = plan(load_jobs([p for p in args.projects.split(",") if p]), stages)

    total = sum(j["est_hours"] for j in jobs if not done(j))
    print(f"{len(jobs)} jobs selected, {total:.1f} est. GPU-h remaining (stages: {','.join(stages)})")
    for j in jobs:
        flag = "DONE" if done(j) else ("BLOCKED" if j.get("_blocked") else "")
        print(f"  {j['stage']:8} {j['id']:40} {j['gpu_gb']:>4}G gpu {j['cpu_gb']:>4}G cpu "
              f"{j['est_hours']:>6.2f} h  {flag}")
    if args.dry_run:
        return

    for f in [w for w in args.wait_for.split(",") if w]:
        if not (ROOT / f).exists():
            log(f"waiting for {f}")
        while not (ROOT / f).exists():
            if STOP.exists():
                log("STOP file present; exiting"); return
            time.sleep(120)

    state = json.load(open(STATE)) if STATE.exists() else {}
    failed = set()
    log(f"start: {len(jobs)} jobs, stages {stages}")
    for j in jobs:
        if STOP.exists():
            log("STOP file present; exiting"); break
        if done(j):
            continue
        bad_deps = [d for d in j["depends_on"] if d in failed]
        if j.get("_blocked") or bad_deps or not external_ready(j):
            reason = j.get("_blocked") or (f"dependency failed: {bad_deps}" if bad_deps else "external dependency missing")
            log(f"SKIP {j['id']}: {reason}"); failed.add(j["id"]); state[j["id"]] = "skipped: " + reason
            continue
        log(f"RUN  {j['id']} ({j['stage']}, {j['gpu_gb']}G gpu, est {j['est_hours']} h)")
        result = run_job(j, args)
        log(f"     {j['id']}: {result}")
        state[j["id"]] = result
        json.dump(state, open(STATE, "w"), indent=1)
        if not result.startswith("ok"):
            failed.add(j["id"])
    log(f"end: {sum(1 for j in jobs if done(j))}/{len(jobs)} done, {len(failed)} failed or skipped")


if __name__ == "__main__":
    sys.exit(main())
