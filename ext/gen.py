"""Resumable generation (copy of src/evalgen.generate with a chat-template option and JSONL output).

One record per problem is appended to out_path as soon as it is generated; rerunning skips recorded ids.
Chat mode: the user turn asks for the function, the assistant turn is prefilled with "```python\\n" + prompt, so the
model continues the body and the completion-only convention is unchanged (same stop words, same scoring).
"""
import gc
import json
import os
import time

DEVICE = os.environ.get("WM_DEVICE", "cuda")
INSTR = "Complete the following Python function. Reply with the complete function in a single python code block.\n\n```python\n{prompt}\n```"


def build_prefix(tok, prompt, chat):
    if not chat:
        return prompt
    msg = tok.apply_chat_template([{"role": "user", "content": INSTR.format(prompt=prompt)}], tokenize=False,
                                  add_generation_prompt=True)
    return msg + "```python\n" + prompt


def generate_jsonl(model_id, probs, stop, n, temp, max_new, bs, out_path, meta, make_processors=None, chat=False, seed=0):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.evalgen import cut_at_stop
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["id"] for l in open(out_path) if l.strip()}
    todo = [i for i in range(len(probs)) if probs[i]["id"] not in done]
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, attn_implementation="sdpa",
                                                 trust_remote_code=True).to(DEVICE).eval()
    vocab = model.get_output_embeddings().weight.shape[0]
    print("output vocab", vocab, "todo", len(todo), flush=True)
    todo.sort(key=lambda i: len(probs[i]["prompt"]))
    t0 = time.time()

    def run_chunk(chunk, ci):
        torch.manual_seed(seed * 100003 + ci)
        enc = tok([build_prefix(tok, probs[i]["prompt"], chat) for i in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=not chat).to(DEVICE)
        g = None
        try:
            with torch.no_grad():
                g = model.generate(**enc, do_sample=temp > 0, temperature=temp or None, top_p=0.95 if temp > 0 else None,
                                   max_new_tokens=max_new, num_return_sequences=n, stop_strings=stop, tokenizer=tok,
                                   pad_token_id=tok.pad_token_id,
                                   logits_processor=make_processors(vocab) if make_processors else None)
        except torch.OutOfMemoryError:
            pass
        if g is None:
            del enc
            gc.collect()
            torch.cuda.empty_cache()
            if len(chunk) == 1:
                raise RuntimeError("OOM on a single problem")
            h = len(chunk) // 2
            run_chunk(chunk[:h], ci)
            run_chunk(chunk[h:], ci + 1000)
            return
        texts = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        with open(out_path, "a") as f:
            for r, i in enumerate(chunk):
                f.write(json.dumps(dict(id=probs[i]["id"], samples=[cut_at_stop(t, stop) for t in texts[r * n:(r + 1) * n]],
                                        vocab=vocab, **meta)) + "\n")

    for ci, b in enumerate(range(0, len(todo), bs)):
        run_chunk(todo[b:b + bs], ci)
        print(f"{out_path} {min(b + bs, len(todo))}/{len(todo)} {round(time.time() - t0)}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
