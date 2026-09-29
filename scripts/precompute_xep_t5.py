"""Precompute Wan T5 embeddings for every prompt of a LIBERO-xep cache (``index.json`` tasks).

Writes the ``text_embedding_cache_path`` format of ``scripts/precompute_t5_embeddings.py``
(``{"metadata": text_cache_metadata(model_path), "embeddings": {prompt: (context, seq_lens)}}``).
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch

from openwam.model.video_backbone.wan.encode import encode_text, text_cache_metadata
from openwam.model.video_backbone.wan.loader import load_text_components


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model-path", default="/mnt/cpfs/shared/models/base/Wan2.2-TI2V-5B")
    args = ap.parse_args()
    index = json.loads((Path(args.cache_dir) / "index.json").read_text())
    prompts = sorted({""} | {ep["task"].strip() for ep in index["episodes"]})
    holder = load_text_components(args.model_path, device="cuda")
    embeddings = {}
    with torch.inference_mode():
        for prompt in prompts:
            context, seq_lens = encode_text([prompt], tokenizer=holder.tokenizer, text_encoder=holder.text_encoder, device="cuda")
            embeddings[prompt] = (context.to(torch.bfloat16).cpu(), seq_lens.cpu())
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".tmp", delete=False) as f:
        torch.save({"metadata": text_cache_metadata(args.model_path), "embeddings": embeddings}, f)
        tmp = f.name
    os.replace(tmp, out)
    print(f"saved {len(embeddings)} prompts -> {out}")


if __name__ == "__main__":
    main()
