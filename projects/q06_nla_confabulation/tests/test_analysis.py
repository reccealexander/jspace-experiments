"""The H1-vs-H2 analysis on synthetic scored rows: null features give no evidence;
a planted target-readout signal is detected only by the target features."""

import numpy as np

from q06.pipeline import _clogit, _ranking_tests


def _rows(n, target_signal, seed=0, n_rand=10):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        k = 1 + n_rand + 4
        src = ["focal"] + ["random"] * n_rand + ["text_alt"] * 2 + ["target_alt"] * 2
        feats = {f: rng.normal(size=k) for f in ("slot_text", "slot_null", "output", "logit_read", "jlens_read", "jlens_band")}
        if target_signal:
            feats["jlens_read"][0] = feats["jlens_read"].max() + abs(rng.normal())
            feats["jlens_band"][0] = feats["jlens_band"].max() + abs(rng.normal())
        r = {"cid": f"c{i // 2}", "verdict": "absent", "role": "context", "candidates": [f"e{j}" for j in range(k)],
             "cand_source": src, "slot_text": feats["slot_text"].tolist(), "slot_text_rank": list(range(1, k + 1)),
             "slot_null": feats["slot_null"].tolist(), "slot_null_rank": list(range(1, k + 1)),
             "readouts": {f: (feats[f].tolist(), (np.argsort(-feats[f]).argsort() + 1).tolist())
                          for f in ("output", "logit_read", "jlens_read", "jlens_band")}}
        rows.append(r)
    return rows


def test_null_features_give_no_evidence():
    out = _clogit(_rows(120, False, seed=1))
    assert out["lr_tests"]["full_vs_prior"]["p"] > 0.01
    assert out["lr_tests"]["full_vs_target"]["p"] > 0.01


def test_planted_target_signal_detected():
    rows = _rows(120, True, seed=2)
    out = _clogit(rows)
    assert out["lr_tests"]["full_vs_prior"]["p"] < 1e-6
    assert out["lr_tests"]["full_vs_target"]["p"] > 0.01
    rk = _ranking_tests(rows)
    assert rk["absent/context"]["jlens_read"]["auc_vs_random"]["point"] == 1.0
    assert abs(rk["absent/context"]["slot_text"]["auc_vs_random"]["point"] - 0.5) < 0.1
    assert rk["auc_target_minus_text/jlens_read"]["lo"] > 0.3
