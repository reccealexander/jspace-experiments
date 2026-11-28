"""CPU probe 2: ChatML without the <think> block; also check embedding norms of the added tokens in Base."""
import time, torch, transformers
tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
m = transformers.AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.bfloat16, device_map="cpu")
E = m.get_input_embeddings().weight.float()
for t in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>", " the"]:
    i = tok.convert_tokens_to_ids(t) if t.startswith("<") else tok.encode(t)[0]
    print(f"{t!r} id={i} |e|={E[i].norm():.3f}")
print("median |e|", E[:151643].norm(dim=-1).median().item(), flush=True)
stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
qs = ["Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
      "Give me three tips for staying productive while working from home."]
for q in qs:
    text = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
    ids = tok(text, return_tensors="pt").input_ids
    t = time.time()
    out = m.generate(ids, max_new_tokens=160, do_sample=False, eos_token_id=stop, pad_token_id=tok.pad_token_id)
    new = out[0, ids.shape[1]:]
    print(f"--- {len(new)} tok {time.time()-t:.1f}s last={tok.decode(new[-1:])!r}\n{tok.decode(new)[:500]!r}", flush=True)
