import numpy as np

from q08 import fingerprint as FP

ARMS = ["fkl", "rkl", "sft", "grpo"]


def fake_profiles(arm, seed, noise=0.05, n=28):
    rng = np.random.default_rng(100 * ARMS.index(arm) + seed)
    d = np.arange(n) / (n - 1)
    centre = {"fkl": 0.9, "rkl": 0.5, "sft": 0.2, "grpo": 0.98}[arm]
    bump = np.exp(-((d - centre) ** 2) / 0.02) + 0.1
    def nz():
        return noise * rng.standard_normal(n)
    return {"weights": {"attn": list(bump + nz()), "mlp": list(2 * bump + nz())},
            "act": {"cka_base": list(1 - 0.1 * bump + nz() * 0.1), "ff_overlap_base": list(1 - 0.2 * bump + nz() * 0.1)}}


def refs(noise=0.05):
    return [{"label": a, "seed": s, "profiles": fake_profiles(a, s, noise)} for a in ARMS for s in (0, 1)]


def test_depth_bins():
    x = np.arange(28, dtype=float)
    b = FP.depth_bins(x, 10)
    assert len(b) == 10 and np.all(np.diff(b) > 0)
    assert len(FP.depth_bins(np.arange(5.0), 10)) == 10


def test_separable_arms_are_classified_and_query_assigned():
    q = {"like_rkl": fake_profiles("rkl", 7), "scaled_fkl": {k: {kk: list(5 * np.asarray(vv)) if k == "weights" else vv
                                                                for kk, vv in v.items()} for k, v in fake_profiles("fkl", 9).items()}}
    out = FP.run_fingerprint(refs(), q, n_perm=200)
    assert out["loo"]["accuracy"] == 1.0 and out["permutation"]["p"] < 0.05
    assert out["separability"]["ratio"] > 2
    assert out["queries"]["like_rkl"]["assign"]["assigned"] == "rkl"
    assert out["queries"]["like_rkl"]["mixture"]["weights"]["rkl"] > 0.6
    # shape normalisation: a 5x larger weight change is still the same fingerprint
    assert out["queries"]["scaled_fkl"]["assign"]["nearest"] == "fkl"
    assert set(out["features"]) == {"w_attn", "w_mlp", "res_change", "ff_readout_change"}


def test_mixture_recovers_weights_and_none_of_the_above():
    R = refs(noise=0.0)
    X = np.stack([FP.profile_vector(r["profiles"], FP.available_features([r["profiles"] for r in R])) for r in R])
    labels = [r["label"] for r in R]
    _, C = FP._centroids(X, labels, list(range(len(X))))
    x = 0.7 * C[1] + 0.3 * C[2]  # labels sorted: fkl, grpo, rkl, sft
    mix = FP.mixture(x, X, labels)
    assert abs(mix["weights"]["grpo"] - 0.7) < 1e-6 and abs(mix["weights"]["rkl"] - 0.3) < 1e-6
    Xn = X + 0.01 * np.random.default_rng(1).standard_normal(X.shape)
    a = FP.assign(np.random.default_rng(0).standard_normal(X.shape[1]) * 10, Xn, labels)
    assert a["assigned"] == "none"


def test_noise_only_arms_are_not_separable():
    rng = np.random.default_rng(0)
    R = [{"label": a, "seed": s, "profiles": {"weights": {"attn": list(rng.standard_normal(28)), "mlp": list(rng.standard_normal(28))}}}
         for a in ARMS for s in (0, 1)]
    out = FP.run_fingerprint(R, {}, n_perm=300)
    assert out["permutation"]["p"] > 0.05 or out["loo"]["accuracy"] <= 0.5


def test_single_seed_runs_without_seed_statistics():
    R = [r for r in refs() if r["seed"] == 0]
    out = FP.run_fingerprint(R, {"q": fake_profiles("sft", 3)}, n_perm=10)
    assert out["loo"] is None and "permutation" not in out
    assert out["queries"]["q"]["assign"]["assigned"] == "none"  # no seed spread -> cannot certify a match
    assert out["queries"]["q"]["assign"]["nearest"] == "sft"


def test_nonfinite_features_are_dropped_and_reported():
    R = refs()
    R[0]["profiles"]["weights"]["attn"][3] = float("nan")
    out = FP.run_fingerprint(R, {}, n_perm=0)
    assert "w_attn" not in out["features"] and out["dropped_features"]["w_attn"] == "non-finite or empty"
    assert out["dropped_features"]["lens_geom_change"] == "missing"
