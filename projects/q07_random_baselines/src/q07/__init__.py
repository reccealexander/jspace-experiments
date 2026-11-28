"""Q07: do transcoders, CLTs and the J-lens beat frozen / random / neuron baselines?

Modules
- model:        loading, tiny test configs, weight randomisation, the replay forward
- data:         token files and the shuffled activation buffer
- transcoder:   TopK per-layer transcoder (PLT) and cross-layer transcoder (CLT), arm inits
- replacement:  a common interface over PLT / CLT / sparsified-MLP neuron baselines
- train:        the trainer (checkpointed, resumable, frozen-component options)
- fidelity:     FVU, single-layer splice KL / CE recovered, full-replacement KL
- attribution:  minimal attribution graphs (local replacement model), replacement/completeness scores
- faithfulness: node-ablation agreement and circuit sufficiency
- lens_controls: J-lens fits on randomised Qwen3 and lens evaluation
"""
