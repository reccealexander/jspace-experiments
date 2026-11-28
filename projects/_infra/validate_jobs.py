"""Validate a project's jobs.json against the queue contract in projects/README.md.

usage: python projects/_infra/validate_jobs.py projects/<dir>/jobs.json [...]
"""
import json
import sys

STAGES = {"download", "smoke", "main", "followup"}
REQUIRED = {"id": str, "stage": str, "cmd": str, "cpu_gb": (int, float), "gpu_gb": (int, float),
            "est_hours": (int, float), "depends_on": list, "done_marker": str,
            "models": list, "resumable": bool, "description": str}


def check(path):
    errs = []
    spec = json.load(open(path))
    proj = spec.get("project")
    if not proj or f"projects/{proj}/" not in path.replace("\\", "/") + "/" and not path.endswith(f"{proj}/jobs.json"):
        errs.append(f"'project' ({proj!r}) must match the directory name")
    jobs = spec.get("jobs", [])
    ids = [j.get("id") for j in jobs]
    if len(set(ids)) != len(ids):
        errs.append("duplicate job ids")
    main_hours = 0.0
    for j in jobs:
        jid = j.get("id", "?")
        for k, t in REQUIRED.items():
            if k not in j:
                errs.append(f"{jid}: missing {k}")
            elif not isinstance(j[k], t):
                errs.append(f"{jid}: {k} has wrong type")
        if j.get("stage") not in STAGES:
            errs.append(f"{jid}: stage must be one of {sorted(STAGES)}")
        if j.get("cpu_gb", 0) + j.get("gpu_gb", 0) > 75:
            errs.append(f"{jid}: cpu_gb + gpu_gb > 75")
        if j.get("stage") == "smoke" and j.get("est_hours", 0) > 0.5:
            errs.append(f"{jid}: smoke jobs must be <= 0.5 h")
        if j.get("est_hours", 0) > 2 and not j.get("resumable"):
            errs.append(f"{jid}: jobs > 2 h must be resumable")
        if proj and not j.get("done_marker", "").startswith(f"projects/{proj}/"):
            errs.append(f"{jid}: done_marker must live under projects/{proj}/")
        for d in j.get("depends_on", []):
            if d not in ids and not d.startswith("external:"):
                errs.append(f"{jid}: unknown dependency {d}")
        if j.get("stage") == "main":
            main_hours += j.get("est_hours", 0)
    if not any(j.get("stage") == "smoke" for j in jobs):
        errs.append("no smoke job")
    return errs, main_hours, len(jobs)


if __name__ == "__main__":
    bad = False
    for p in sys.argv[1:]:
        errs, h, n = check(p)
        status = "OK" if not errs else "FAIL"
        print(f"{status} {p}: {n} jobs, {h:.1f} GPU-h in main" + ("" if h <= 24 else "  (over the 24 GPU-h stage-1 budget)"))
        for e in errs:
            print("   -", e)
        bad |= bool(errs)
    sys.exit(1 if bad else 0)
