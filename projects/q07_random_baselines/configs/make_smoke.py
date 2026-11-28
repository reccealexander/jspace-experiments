import re
s = open("configs/main.yaml").read()
s = s.replace("# Q07 Stage 1, Qwen3-0.6B.", "# Q07 SMOKE (Qwen3-0.6B). Generated from configs/main.yaml: only sizes differ.")
s = s.replace("results/main", "results/smoke")
s = s.replace("  train: &plt_train\n    tokens: 30000000", "  train: &plt_train\n    tokens: 204800")
s = s.replace("  train:\n    tokens: 30000000", "  train:\n    tokens: 102400")
for a, b in [("n_prompts: 200", "n_prompts: 3"), ("eval_rows: 30", "eval_rows: 4"),
             ("perturb_layers: [4, 8, 11, 14, 18, 22, 25]", "perturb_layers: [8, 18]"),
             ("perturb_rows: 16", "perturb_rows: 2"), ("perturb_dirs: 16", "perturb_dirs: 4"),
             ("n_val_rows: 32", "n_val_rows: 8"), ("graph_val_prompts: 48", "graph_val_prompts: 2"),
             ("graph_eval_prompts: 16", "graph_eval_prompts: 1"), ("max_feature_rows: 2048", "max_feature_rows: 64"),
             ("ablation_nodes: 32", "ablation_nodes: 8"), ("neuron_k: [32, 64, 128, 256, 512]", "neuron_k: [32, 512]"),
             ("log_every: 100", "log_every: 20"), ("dead_tokens: 1000000", "dead_tokens: 40000"), ("ckpt_minutes: 20", "ckpt_minutes: 5")]:
    assert a in s, a
    s = s.replace(a, b)
open("configs/smoke.yaml", "w").write(s)
