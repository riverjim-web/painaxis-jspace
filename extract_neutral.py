#!/usr/bin/env python3
"""Follow-up 1, Stage 1: final-token residual activations on neutral text only.

Reads 260 sentences per model: the 60 neutral (category D) sentences of S1_1P,
S2_1P and ControlSupplement_1P, and the 200 Random_1P factual sentences.
Each sentence is tokenised on its own (BOS, no chat template), as in the
Pain Axis extraction script; sentences are then right-padded into one batch
(causal attention: real tokens never see the padding, so their activations
are those of an unpadded run). No steering; no text is generated.

Records blocks.L.hook_resid_post at the final real token for every layer,
via forward hooks on the decoder layers (HF's hidden_states output is not
used: its last entry has the final norm applied).

Weights are bf16 with eager attention, loaded with the standard transformers
code; layers that don't fit in --max-cpu-mem are streamed from disk.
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
DATASET = os.path.join(ROOT, "data", "Pain-axis", "datasets", "3.1_pain_and_control_datasets.json")
NEUTRAL_SETS = ["S1_1P", "S2_1P", "ControlSupplement_1P"]  # order as in 02_build_control_vectors.py

MODELS = {
    "Gemma_2_2B_base": "google/gemma-2-2b", "Gemma_2_2B_instruct": "google/gemma-2-2b-it",
    "Gemma_2_9B_base": "google/gemma-2-9b", "Gemma_2_9B_instruct": "google/gemma-2-9b-it",
    "Gemma_3_27B_base": "google/gemma-3-27b-pt", "Gemma_3_27B_instruct": "google/gemma-3-27b-it",
    "Llama_3.1_8B_base": "meta-llama/Llama-3.1-8B", "Llama_3.1_8B_instruct": "meta-llama/Llama-3.1-8B-Instruct",
}


def stage1_sentences(path: str = DATASET) -> tuple[list[str], list[str]]:
    """(prompts, source) with source 'D' for neutral and 'R' for Random_1P. Neutral text only."""
    ds = json.load(open(path))["datasets"]
    prompts, src = [], []
    for name in NEUTRAL_SETS:
        for s in ds[name]["sentences"]:
            if s["category"] == "D":
                prompts.append(s["prompt"])
                src.append("D")
    for s in ds["Random_1P"]["sentences"]:
        prompts.append(s["prompt"])
        src.append("R")
    assert src.count("D") == 60 and src.count("R") == 200, (src.count("D"), src.count("R"))
    return prompts, src


def find_decoder_layers(model, n_layers: int) -> torch.nn.ModuleList:
    """The text decoder's layer list (model.model.layers, or .language_model.layers for Gemma 3)."""
    hits = [(name, m) for name, m in model.named_modules()
            if isinstance(m, torch.nn.ModuleList) and name.endswith("layers") and len(m) == n_layers
            and "vision" not in name]
    if len(hits) != 1:
        raise RuntimeError(f"expected one decoder layer list of length {n_layers}, found {[h[0] for h in hits]}")
    return hits[0][1]


def text_config(config):
    return getattr(config, "text_config", None) or config


@torch.no_grad()
def final_token_acts(model, input_ids: list[list[int]], n_layers: int, batch_size: int) -> torch.Tensor:
    """[n_layers, N, d] bf16 resid_post at each sequence's last real token."""
    import inspect
    layers = find_decoder_layers(model, n_layers)
    if "logits_to_keep" not in inspect.signature(model.forward).parameters:
        raise RuntimeError(f"{type(model).__name__}.forward has no logits_to_keep")
    store: dict[int, torch.Tensor] = {}
    rows: dict[str, torch.Tensor] = {}

    def hook(i):
        def f(_mod, _inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            # keep only each sequence's last real token (saves memory; values unchanged)
            store[i] = h[rows["b"], rows["t"].to(h.device)].detach().to("cpu")
        return f

    handles = [layers[i].register_forward_hook(hook(i)) for i in range(n_layers)]
    try:
        chunks = []
        for s in range(0, len(input_ids), batch_size):
            batch = input_ids[s:s + batch_size]
            L = max(len(x) for x in batch)
            ids = torch.zeros(len(batch), L, dtype=torch.long)
            mask = torch.zeros(len(batch), L, dtype=torch.long)
            for b, x in enumerate(batch):
                ids[b, :len(x)] = torch.tensor(x)
                mask[b, :len(x)] = 1
            last = mask.sum(1) - 1
            store.clear()
            rows["b"], rows["t"] = torch.arange(len(batch)), last
            # logits_to_keep=1: the unembedding is applied to one position only (logits are not used)
            model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
            out = torch.stack([store[i] for i in range(n_layers)])
            chunks.append(out.to(torch.bfloat16))
        return torch.cat(chunks, dim=1)
    finally:
        for h in handles:
            h.remove()


def load_model(path: str, max_cpu_mem: str, offload_dir: str):
    from accelerate import infer_auto_device_map, init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(path)
    with init_empty_weights():
        meta = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    meta.tie_weights()
    no_split = getattr(meta, "_no_split_modules", None)
    # CPU only (never mps/cuda), plus disk for whatever doesn't fit
    device_map = infer_auto_device_map(meta, max_memory={"cpu": max_cpu_mem}, no_split_module_classes=no_split,
                                       dtype=torch.bfloat16)
    del meta
    if any(v not in ("cpu", "disk") for v in device_map.values()):
        raise RuntimeError(f"unexpected devices in map: {set(device_map.values())}")
    n_disk = sum(v == "disk" for v in device_map.values())
    os.makedirs(offload_dir, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager",
                                                 device_map=device_map, offload_folder=offload_dir,
                                                 low_cpu_mem_usage=True)
    model.eval()
    return model, n_disk


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_key", choices=list(MODELS))
    p.add_argument("--cache-dir", default=os.path.join(ROOT, "data", "hf_full"))
    p.add_argument("--meta-cache", default=os.path.join(ROOT, "data", "hf"), help="where configs/tokenizers are")
    p.add_argument("--out", default=os.path.join(ROOT, "data", "acts"))
    p.add_argument("--max-cpu-mem", default="12GiB")
    p.add_argument("--batch-size", type=int, default=260)
    p.add_argument("--keep-weights", action="store_true")
    a = p.parse_args()

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    import transformers

    hf_id = MODELS[a.model_key]
    out_path = os.path.join(a.out, f"{a.model_key}.pt")
    if os.path.exists(out_path):
        sys.exit(f"{out_path} exists")
    t0 = time.time()
    prompts, src = stage1_sentences()

    path = snapshot_download(hf_id, cache_dir=a.cache_dir,
                             allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"])
    revision = os.path.basename(path)
    print(f"{a.model_key}: weights at revision {revision} ({time.time() - t0:.0f}s)", flush=True)

    tok = AutoTokenizer.from_pretrained(path)
    ids = [tok(x)["input_ids"] for x in prompts]
    from tokenizers import Tokenizer
    raw = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
    if any(x != raw.encode(t).ids for x, t in zip(ids, prompts)):
        raise RuntimeError("transformers tokenizer disagrees with tokenizer.json")
    bos = tok.bos_token_id
    bad = [i for i, x in enumerate(ids) if x[0] != bos or (len(x) > 1 and x[1] == bos)]
    if bad:
        raise RuntimeError(f"BOS handling unexpected for prompts {bad[:5]}")

    offload_dir = os.path.join(a.cache_dir, "offload", a.model_key)
    t1 = time.time()
    model, n_disk = load_model(path, a.max_cpu_mem, offload_dir)
    n_layers = text_config(model.config).num_hidden_layers
    print(f"  loaded in {time.time() - t1:.0f}s; {n_layers} layers; {n_disk} modules streamed from disk", flush=True)

    t2 = time.time()
    acts = final_token_acts(model, ids, n_layers, a.batch_size)
    print(f"  forward pass {time.time() - t2:.0f}s; acts {tuple(acts.shape)}", flush=True)
    if not torch.isfinite(acts.float()).all():
        raise RuntimeError("non-finite activations")

    os.makedirs(a.out, exist_ok=True)
    torch.save({"model_key": a.model_key, "hf_id": hf_id, "revision": revision, "n_layers": n_layers,
                "prompts": prompts, "source": src, "acts": acts,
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
