"""configs/cpu_mini.yaml: the whole pipeline on CPU with the real Qwen3-0.6B at toy sizes (not a job;
an infrastructure check). Generated from smoke.yaml."""
s = open("configs/smoke.yaml").read()
s = s.replace("# Q07 SMOKE (Qwen3-0.6B).", "# Q07 CPU-MINI (Qwen3-0.6B, CPU, toy sizes; not a job).")
for a, b in [("results/smoke", "results/cpu_mini"),
             ("n_features: 8192, k: 32}", "n_features: 256, k: 32}"),
             ("n_features: 2048, k: 16}", "n_features: 128, k: 16}"),
             ("    tokens: 204800", "    tokens: 8192"), ("    tokens: 102400", "    tokens: 4096"),
             ("cap_tokens: 32768", "cap_tokens: 2048"), ("batch: 4096", "batch: 1024"), ("batch: 2048", "batch: 1024"), ("stat_tokens: 32768", "stat_tokens: 1024"),
             ("seqs_per_fwd: 32", "seqs_per_fwd: 4"), ("n_prompts: 3", "n_prompts: 1"), ("dim_batch: 128", "dim_batch: 16"),
             ("eval_rows: 4", "eval_rows: 1"), ("perturb_layers: [8, 18]", "perturb_layers: [8]"),
             ("perturb_rows: 2", "perturb_rows: 1"), ("perturb_dirs: 4", "perturb_dirs: 2"),
             ("n_val_rows: 8", "n_val_rows: 2"), ("val_batch: 8", "val_batch: 2"),
             ("graph_val_prompts: 2", "graph_val_prompts: 1"), ("graph_T: 32", "graph_T: 16"),
             ("max_feature_rows: 64", "max_feature_rows: 16"), ("ablation_nodes: 8", "ablation_nodes: 4"),
             ("neuron_k: [32, 512]", "neuron_k: [32]"), ("log_every: 20", "log_every: 1"), ("  dtype: float32", "  dtype: bfloat16")]:
    assert a in s, a
    s = s.replace(a, b)
open("configs/cpu_mini.yaml", "w").write(s)
