import numpy as np

from q06 import contexts as X
from q06 import stats as S


def test_auc_wilson():
    assert S.auc([3], [1, 2]) == 1.0 and S.auc([1], [1]) == 0.5
    p, lo, hi = S.wilson(5, 10)
    assert p == 0.5 and lo < 0.5 < hi


def test_clogit_recovers_signal_and_lr_test():
    rng = np.random.default_rng(0)
    sets, chosen = [], []
    for _ in range(300):
        X_ = rng.normal(size=(8, 2))  # feature 0 drives choice, feature 1 is noise
        u = 2.0 * X_[:, 0]
        p = np.exp(u - u.max())
        p /= p.sum()
        c = rng.choice(8, p=p)
        X_[[0, c]] = X_[[c, 0]]
        sets.append(X_)
        chosen.append(0)
    out = S.clogit_compare(sets, chosen, ["a", "b"], {"a": ["a"], "b": ["b"], "ab": ["a", "b"]},
                           clusters=list(range(300)), B=20)
    assert out["ab"]["beta"][0] > 1.0 and abs(out["ab"]["beta"][1]) < 0.4
    assert out["lr_tests"]["ab_vs_b"]["p"] < 1e-6 and out["lr_tests"]["ab_vs_a"]["p"] > 0.01


def test_cluster_bootstrap():
    units = [{"x": float(i % 2)} for i in range(40)]
    r = S.cluster_bootstrap(units, [i // 2 for i in range(40)], lambda us: float(np.mean([u["x"] for u in us])), B=200)
    assert abs(r["point"] - 0.5) < 1e-9 and r["lo"] <= 0.5 <= r["hi"]


def test_context_builders(tiny):
    import os

    tok = tiny["tok"]
    nat = X.build_natural(tok, {"corpus": {"source": "jsonl", "path": tiny["corpus"]}, "n_passages": 3,
                                "max_tokens": 80, "min_position": 8, "future_window": 8}, seed=0)
    assert nat
    for c in nat:
        for p, kind in c.meta["position_kind"].items():
            if kind == "pre_entity":
                assert X._starts_specific(tok, c.ids, int(p) + 1)
    unc = X.build_uncertainty(tok, {"n_arithmetic": 5, "n_capitals": 3}, seed=0)
    for c in unc:
        if c.meta["kind"] == "arithmetic":
            assert c.meta["answer"].startswith(tok.decode(c.ids).split("= ")[1])
            assert len(c.meta["candidate_cont_ids"]) == 10
        else:
            assert c.meta["answer"] in c.meta["candidates"]
    data = os.path.join(os.path.dirname(__file__), "..", "data", "personaqa")
    ft = X.build_finetuned(tok, {"personas_truth": f"{data}/personas_shuffled.jsonl",
                                 "personas_prior": f"{data}/personas_base.jsonl", "n_personas": 3,
                                 "attributes": ["favorite_food"]}, seed=0)
    assert len(ft) == 3
    for c in ft:
        assert tok.decode(c.ids).endswith("favorite food is")
        assert c.meta["answer"] in c.meta["candidates"] and c.meta["prior_answer"]
