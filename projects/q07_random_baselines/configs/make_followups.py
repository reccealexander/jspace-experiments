"""Generate the follow-up configs from configs/main.yaml (run from the project dir)."""
s = open("configs/main.yaml").read()

long = s.replace("# Q07 Stage 1, Qwen3-0.6B.", "# Q07 follow-up: under-training control (trained PLT at 2x tokens). From main.yaml.")
long = long.replace("results/main", "results/long")
long = long.replace("  train: &plt_train\n    tokens: 30000000", "  train: &plt_train\n    tokens: 60000000")
open("configs/followup_long.yaml", "w").write(long)

big = s.replace("# Q07 Stage 1, Qwen3-0.6B.", "# Q07 Stage 2: Qwen3-1.7B. From main.yaml.")
for a, b in [("model: Qwen/Qwen3-0.6B", "model: Qwen/Qwen3-1.7B"), ("results/main", "results/f1p7b"),
             ("wt103_train_s256.npy", "wt103_train_s256.npy"),
             ("module: {kind: plt, layers: all, n_features: 8192, k: 32}", "module: {kind: plt, layers: all, n_features: 16384, k: 64}"),
             ("module: {kind: plt, layers: [3, 10, 17, 24], n_features: 8192, k: 32}", "module: {kind: plt, layers: [3, 10, 17, 24], n_features: 16384, k: 64}"),
             ("module: {kind: clt, layers: all, n_features: 2048, k: 16}", "module: {kind: clt, layers: all, n_features: 2048, k: 16}"),
             ("layer_chunk: 7", "layer_chunk: 4"),
             ("prompts: lenses/ours/qwen3-0.6b/prompts.json", "prompts: lenses/ours/qwen3-1.7b/prompts.json"),
             ("trained_lens: lenses/ours/qwen3-0.6b/lens_n466.pt", "trained_lens: lenses/ours/qwen3-1.7b/lens_n466.pt"),
             ("neuron_k: [32, 64, 128, 256, 512]", "neuron_k: [64, 128, 256, 512, 1024]"),
             ("hanna_plt: {path: projects/q07_random_baselines/external/qwen3-0.6b-transcoders-lowl0, input_mode: auto}",
              "hanna_plt: {path: projects/q07_random_baselines/external/qwen3-1.7b-transcoders-lowl0, input_mode: auto}")]:
    assert a in big, a
    big = big.replace(a, b)
open("configs/followup_1p7b.yaml", "w").write(big)
