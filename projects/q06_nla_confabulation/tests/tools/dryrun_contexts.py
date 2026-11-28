"""CPU dry run of the 'contexts' stage of a real config (tokenizer + data paths only)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from run import load_config  # noqa: E402

from q06.pipeline import Run  # noqa: E402

cfg = load_config(sys.argv[1])
cfg["out_dir"] = sys.argv[2]
run = Run(cfg)
for arm in cfg["arms"]:
    run.stage_contexts(arm)
    ctxs = run.contexts(arm)
    c = ctxs[0]
    print(arm, len(ctxs), "contexts,", sum(len(x.positions) for x in ctxs), "positions; e.g.",
          repr(run.tok.decode(c.ids[max(0, c.positions[0] - 25): c.positions[0] + 1])), "| meta:",
          json.dumps({k: v for k, v in c.meta.items() if k not in ("candidates", "candidate_cont_ids")})[:200])
