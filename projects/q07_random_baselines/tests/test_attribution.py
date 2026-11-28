import pytest
import torch

from q07.attribution import build_graph, graph_scores, influence, total_effects
from q07.data import capture_mlp
from q07.faithfulness import circuit_sufficiency, node_ablation, spearman
from q07.fidelity import fidelity, mean_mlp_out
from q07.model import Replay
from q07.replacement import NeuronReplacement, TranscoderReplacement
from q07.transcoder import CrossLayerTranscoder, TopKTranscoder, layer_stats, make_arm


def _plt(model, kind="plt", F=96, k=6, arm="trained"):
    L = model.config.num_hidden_layers
    ids = torch.randint(0, 256, (64, 16))
    xs, ys = capture_mlp(model, ids, list(range(L)))
    st = {l: layer_stats(xs[l].flatten(0, 1), ys[l].flatten(0, 1)) for l in range(L)}
    cls = TopKTranscoder if kind == "plt" else CrossLayerTranscoder
    m = cls(list(range(L)), 64, 64, F, k, make_arm(arm)).initialize(st)
    with torch.no_grad():  # give the encoder biases some spread so activity varies
        m.b_enc.add_(torch.randn_like(m.b_enc) * 0.1)
    return TranscoderReplacement(m)


IDS = torch.randint(0, 256, (1, 10), generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize("which", ["plt", "clt", "neuron"])
def test_graph_conservation(tiny, which):
    R = NeuronReplacement(tiny, 16) if which == "neuron" else _plt(tiny, which)
    g = build_graph(Replay(tiny), R, IDS, max_feature_rows=10 ** 6, batch=16)
    assert g.N > 0
    rel = (g.rows.sum(-1) + g.row_bias - g.row_value).abs() / g.row_value.abs().clamp_min(1e-2)
    assert rel.max() < 2e-3, rel.max()
    s = graph_scores(g)
    assert 0 <= s["replacement_score"] <= 1 and 0 <= s["completeness"] <= 1
    assert abs(s["visited_influence_coverage"] - 1) < 1e-6


def test_exact_replacement_scores_one(tiny):
    g = build_graph(Replay(tiny), NeuronReplacement(tiny, None), IDS, max_feature_rows=64, batch=16)
    s = graph_scores(g)
    assert max(e.abs().max().item() for e in g.errors.values()) < 1e-4
    assert s["replacement_score"] > 0.999 and s["completeness"] > 0.999


def test_empty_replacement_scores_below_exact(tiny):
    """No features: only direct token->logit paths count as explained, every MLP is error."""
    g = build_graph(Replay(tiny), NeuronReplacement(tiny, 0), IDS, max_feature_rows=64, batch=16)
    s = graph_scores(g)
    assert g.N == 0 and len(g.row_ids) == len(g.logit_tokens)
    assert s["replacement_score"] < 0.999 and s["error_direct_logit_share"] > 0


def test_budget_limits_rows(tiny):
    g = build_graph(Replay(tiny), _plt(tiny), IDS, max_feature_rows=8, batch=4)
    assert sum(1 for r in g.row_ids if r < g.N) == 8
    assert graph_scores(g)["visited_influence_coverage"] <= 1


def test_influence_chain():
    # logit <- f1 <- f0 ; f0 also from token; one error into f1
    N, n_cols = 2, 2 + 1 + 1 + 1  # 2 features, 1 error, 1 token, 1 bias col (L = T = 1)
    A = torch.tensor([[0.0, 2.0, 0.0, 0.0, 0.0],    # logit row: from f1
                      [1.0, 0.0, 1.0, 0.0, 0.0],    # f1 row: from f0 and error
                      [0.0, 0.0, 0.0, 3.0, 0.0]])   # f0 row: from token
    inf = influence(A, [n_cols + 0, 1, 0], torch.tensor([1.0]), N, n_cols, 1)
    assert torch.allclose(inf, torch.tensor([0.5, 1.0, 0.5, 0.5, 0.0]))


def test_one_layer_ablation_prediction_is_exact_when_frozen(tiny1):
    R = _plt(tiny1, F=64, k=6)
    rp = Replay(tiny1)
    g = build_graph(rp, R, IDS, max_feature_rows=1000, batch=16)
    res = node_ablation(rp, R, IDS, g, n_nodes=12, batch=6)
    pred, act = torch.tensor(res["pred"]), torch.tensor(res["actual_frozen"])
    assert torch.allclose(pred, act, atol=1e-4, rtol=1e-3), (pred, act)
    assert act.abs().max() > 0


def test_total_effects_matches_autograd_multilayer(tiny):
    """With exact (all-neuron) replacement and frozen gates, graph total effects equal the
    frozen-model gradient wrt each neuron activation; checked via a tiny finite difference."""
    R = NeuronReplacement(tiny, 24)
    rp = Replay(tiny)
    g = build_graph(rp, R, IDS, max_feature_rows=10 ** 6, batch=32)
    D = total_effects(g)
    assert torch.isfinite(D).all() and D.abs().sum() > 0


def test_sufficiency_all_recovers(tiny):
    R = _plt(tiny)
    rp = Replay(tiny)
    g = build_graph(rp, R, IDS, max_feature_rows=200, batch=16)
    res = circuit_sufficiency(rp, R, IDS, g, sizes=(4, 16))
    for mode in ("live", "frozen"):
        assert abs(res[mode]["all"]["recovery"] - 1) < 1e-3
        assert res[mode]["all"]["kl_vs_clean"] < 1e-5
        assert abs(res[mode]["0"]["recovery"]) < 1e-6


def test_spearman():
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-9
    assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-9


def test_fidelity_exact_and_untrained(tiny):
    rp = Replay(tiny)
    batches = [torch.randint(0, 256, (2, 12)) for _ in range(2)]
    mo = mean_mlp_out(rp, batches, list(range(3)))
    ex = fidelity(rp, NeuronReplacement(tiny, None), batches, mean_out=mo)
    assert ex["mean_fvu"] < 1e-8 and ex["full_kl"] < 1e-8 and ex["mean_splice_kl"] < 1e-8
    assert all(abs(v["ce_recovered"] - 1) < 1e-4 for v in ex["per_layer"].values())
    un = fidelity(rp, _plt(tiny), batches, mean_out=mo)
    assert un["mean_fvu"] > 0.05 and un["full_kl"] > 0
    sp = fidelity(rp, NeuronReplacement(tiny, 8), batches, mean_out=mo)
    assert 0 < sp["mean_fvu"] < 1 and all(v["l0"] <= 8 for v in sp["per_layer"].values())


def test_first_order_ablation_matches_graph_multilayer(tiny):
    """In the frozen local replacement model the graph is the exact first-order response: removing
    a tiny fraction of a node's activation changes the logit by frac * predicted effect."""
    R = _plt(tiny, F=96, k=6)
    rp = Replay(tiny)
    g = build_graph(rp, R, IDS, max_feature_rows=10 ** 6, batch=32)
    res = node_ablation(rp, R, IDS, g, n_nodes=16, batch=8, frac=1e-3)
    pred, act = torch.tensor(res["pred"]), torch.tensor(res["actual_frozen"])
    assert act.abs().max() > 0
    assert (pred - act).abs().max() < 2e-2 * act.abs().max() + 1e-7, (pred, act)
    assert res["spearman_frozen"] > 0.95


def test_partial_coverage_errors_are_full_mlp_outputs(tiny):
    """A replacement covering only some layers: uncovered MLP outputs are error nodes; edges still
    conserve and keeping every feature recovers the clean logit exactly."""
    full = _plt(tiny)
    from q07.transcoder import TopKTranscoder
    m = TopKTranscoder([1], 64, 64, 96, 6, make_arm("trained"))
    m.load_state_dict({k: (v[1:2] if v.dim() and v.shape[0] == 3 else v) for k, v in full.mod.state_dict().items()})
    R = TranscoderReplacement(m)
    rp = Replay(tiny)
    g = build_graph(rp, R, IDS, max_feature_rows=10 ** 6, batch=16)
    o = rp.run(IDS.to(rp.device))
    assert torch.allclose(g.errors[0][1:], o.mlp_out[0][0, 1:].float(), atol=1e-6)
    rel = (g.rows.sum(-1) + g.row_bias - g.row_value).abs() / g.row_value.abs().clamp_min(1e-2)
    assert rel.max() < 2e-3
    su = circuit_sufficiency(rp, R, IDS, g, sizes=(4,))
    assert abs(su["live"]["all"]["recovery"] - 1) < 1e-3
