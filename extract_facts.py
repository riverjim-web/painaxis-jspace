#!/usr/bin/env python3
"""Follow-up 4, part B: final-token activations on the 400 capital-city prompts.

Same procedure as extract_neutral.py (raw text with BOS, no chat template, one forward
pass, resid_post at the last real token of every layer, bf16, eager attention). Neutral
geography facts only; no steering; nothing is generated.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import time

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import extract_neutral as en  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_key", choices=list(en.MODELS))
    p.add_argument("--cache-dir", default=os.path.join(ROOT, "data", "hf_full"))
    p.add_argument("--out", default=os.path.join(ROOT, "data", "acts_facts"))
    p.add_argument("--max-cpu-mem", default="12GiB")
    p.add_argument("--batch-size", type=int, default=200)
    p.add_argument("--keep-weights", action="store_true")
    a = p.parse_args()

    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    import transformers

    hf_id = en.MODELS[a.model_key]
    out_path = os.path.join(a.out, f"{a.model_key}.pt")
    if os.path.exists(out_path):
        sys.exit(f"{out_path} exists")
    t0 = time.time()
    spec = json.load(open(os.path.join(ROOT, "fact_prompts.json")))
    rows = spec["prompts"]
    prompts = [r["prompt"] for r in rows]
    assert len(prompts) == 400

    path = snapshot_download(hf_id, cache_dir=a.cache_dir,
                             allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"])
    revision = os.path.basename(path)
    print(f"{a.model_key}: weights at revision {revision} ({time.time() - t0:.0f}s)", flush=True)

    tok = AutoTokenizer.from_pretrained(path)
    ids = [tok(x)["input_ids"] for x in prompts]
    raw = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
    if any(x != raw.encode(t).ids for x, t in zip(ids, prompts)):
        raise RuntimeError("transformers tokenizer disagrees with tokenizer.json")
    bos = tok.bos_token_id
    bad = [i for i, x in enumerate(ids) if x[0] != bos or (len(x) > 1 and x[1] == bos)]
    if bad:
        raise RuntimeError(f"BOS handling unexpected for prompts {bad[:5]}")

    offload_dir = os.path.join(a.cache_dir, "offload", a.model_key)
    t1 = time.time()
    model, n_disk = en.load_model(path, a.max_cpu_mem, offload_dir)
    n_layers = en.text_config(model.config).num_hidden_layers
    print(f"  loaded in {time.time() - t1:.0f}s; {n_layers} layers; {n_disk} modules streamed from disk", flush=True)

    t2 = time.time()
    acts = en.final_token_acts(model, ids, n_layers, a.batch_size)
    print(f"  forward pass {time.time() - t2:.0f}s; acts {tuple(acts.shape)}", flush=True)
    if not torch.isfinite(acts.float()).all():
        raise RuntimeError("non-finite activations")

    os.makedirs(a.out, exist_ok=True)
    torch.save({"model_key": a.model_key, "hf_id": hf_id, "revision": revision, "n_layers": n_layers,
                "rows": rows, "acts": acts,
                "versions": {"torch": str(torch.__version__), "transformers": str(transformers.__version__)},
                "seconds": time.time() - t0}, out_path)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    print(f"  saved {out_path}; total {time.time() - t0:.0f}s; peak RSS {peak:.1f} GB", flush=True)

    del model
    shutil.rmtree(offload_dir, ignore_errors=True)
    if not a.keep_weights:
        repo_dir = os.path.join(a.cache_dir, "models--" + hf_id.replace("/", "--"))
        shutil.rmtree(repo_dir, ignore_errors=True)
        print(f"  deleted weights {repo_dir}", flush=True)


if __name__ == "__main__":
    main()
