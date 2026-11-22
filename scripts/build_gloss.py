"""Build an English gloss for Qwen3's non-Latin vocabulary tokens (CJK and other
scripts), so lens readouts like 意大利 can be scored as "Italy".

Qwen3-8B (chat, thinking disabled, greedy) translates numbered batches of
unique token strings, one "N. gloss" line per item. Output:
results/gloss/qwen3_gloss.json, mapping token id (str) to a lower-case gloss
("?" for fragments with no standalone meaning). The repo's assets/qwen_gloss is
keyed by Qwen3.5 token ids and does not apply to Qwen3.
"""

import argparse
import json
import os
import re
import time

import torch
import transformers

CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]")
NON_LATIN = re.compile(r"[^\x00-\x7fÀ-ɏ -⁯　-〿＀-￯]")
INSTRUCTION = (
    "Translate each numbered vocabulary token into English. Many tokens are fragments of "
    "words; give the most likely English meaning in 1-3 words, lower case. If a token has "
    "no standalone meaning, write ?. Reply with exactly one line per item, in the form "
    "'N. translation', and nothing else.\n\n"
)


def collect(tok):
    strings: dict[str, list[int]] = {}
    for i in range(len(tok)):
        s = tok.decode([i]).strip()
        if s and s.isprintable() and (CJK.search(s) or NON_LATIN.search(s)):
            strings.setdefault(s, []).append(i)
    return strings


def parse(text, n):
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\.\s*(.*)", line)
        if m and 1 <= int(m.group(1)) <= n:
            out[int(m.group(1)) - 1] = m.group(2).strip().lower()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--vocab_model", default="Qwen/Qwen3-8B")
    parser.add_argument("--out", default="results/gloss/qwen3_gloss.json")
    parser.add_argument("--items_per_prompt", type=int, default=50)
    parser.add_argument("--prompts_per_batch", type=int, default=24)
    parser.add_argument("--max_batches", type=int, default=None, help="for testing")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ckpt = args.out + ".partial.json"

    vocab_tok = transformers.AutoTokenizer.from_pretrained(args.vocab_model)
    strings = collect(vocab_tok)
    keys = list(strings)
    print(f"{len(keys)} unique non-Latin token strings ({sum(map(len, strings.values()))} tokens)")

    done: dict[str, str] = {}
    if os.path.exists(ckpt):
        with open(ckpt) as f:
            done = json.load(f)
    todo = [k for k in keys if k not in done]
    print(f"{len(done)} already glossed, {len(todo)} to go")

    tok = transformers.AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()

    chunks = [todo[i : i + args.items_per_prompt] for i in range(0, len(todo), args.items_per_prompt)]
    start = time.perf_counter()
    for b in range(0, len(chunks), args.prompts_per_batch):
        if args.max_batches is not None and b // args.prompts_per_batch >= args.max_batches:
            break
        batch = chunks[b : b + args.prompts_per_batch]
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": INSTRUCTION + "\n".join(f"{j + 1}. {s}" for j, s in enumerate(c))}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for c in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=14 * args.items_per_prompt, do_sample=False)
        for c, g in zip(batch, gen[:, enc.input_ids.shape[1]:], strict=True):
            parsed = parse(tok.decode(g, skip_special_tokens=True), len(c))
            for j, s in enumerate(c):
                if j in parsed:
                    done[s] = parsed[j]
        with open(ckpt, "w") as f:
            json.dump(done, f, ensure_ascii=False)
        print(f"batch {b // args.prompts_per_batch + 1}/{-(-len(chunks) // args.prompts_per_batch)}: "
              f"{len(done)}/{len(keys)} glossed, {time.perf_counter() - start:.0f}s", flush=True)

    gloss = {str(i): done[s] for s, ids in strings.items() if s in done for i in ids}
    with open(args.out, "w") as f:
        json.dump(gloss, f, ensure_ascii=False)
    missing = [s for s in keys if s not in done]
    print(f"wrote {len(gloss)} token glosses; {len(missing)} strings unparsed (e.g. {missing[:5]})")
    for probe in ["意大利", "欧元", "人民币", "英镑", "鞋", "形状", "德国"]:
        print(f"  {probe} -> {done.get(probe)}")


if __name__ == "__main__":
    main()
