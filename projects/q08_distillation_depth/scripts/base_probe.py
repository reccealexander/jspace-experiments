"""CPU probe: does Qwen3-0.6B-Base follow the chat template and stop at <|im_end|>? (fp32 vs bf16)"""
import time, sys, torch, transformers
tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
tb = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
print("vocab equal:", tok.get_vocab() == tb.get_vocab(), len(tok), len(tb), tb.eos_token, tok.eos_token, flush=True)
q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"
chat = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
plain = "Question: " + q + "\nAnswer:"
stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
for dtype in [torch.float32, torch.bfloat16]:
    m = transformers.AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=dtype, device_map="cpu")
    for name, text in [("plain", plain), ("chat", chat)]:
        ids = tok(text, return_tensors="pt").input_ids
        t = time.time()
        out = m.generate(ids, max_new_tokens=120, do_sample=False, eos_token_id=stop, pad_token_id=tok.pad_token_id)
        new = out[0, ids.shape[1]:]
        print(f"--- {dtype} {name}: {len(new)} tok {time.time()-t:.1f}s last={tok.decode(new[-1:])!r}\n{tok.decode(new)[:400]!r}", flush=True)
    del m
