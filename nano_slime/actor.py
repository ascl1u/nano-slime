"""Actor Layer — continuous generation loop (DESIGN.md Section 2A).

Generates G completions per prompt, attaches per-token log-probs and weight
version, then fires each trajectory into the pending_eval Redis stream.
Periodically hot-reloads weights from the Trainer checkpoint.

Usage:
    python -m nano_slime.actor --model_name_or_path <path> [--redis_url ...]
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Iterator

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nano_slime.config import NanoSlimeConfig
from nano_slime.utils import (
    Trajectory,
    ensure_consumer_group,
    get_latest_version,
    get_redis,
    load_checkpoint,
    prompt_hash,
    stream_push_batch,
)

log = logging.getLogger("nano_slime.actor")


def _prompt_iterator(r, cfg: NanoSlimeConfig) -> Iterator[str]:
    """Pull prompts from the 'prompts' Redis list (blocking pop)."""
    while True:
        result = r.blpop("prompts", timeout=5)
        if result is None:
            continue
        _key, prompt = result
        yield prompt


@torch.no_grad()
def generate_group(
    model,
    tokenizer,
    prompt: str,
    cfg: NanoSlimeConfig,
    device: torch.device,
) -> list[Trajectory]:
    """Generate G completions for a single prompt and extract per-token log-probs."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    outputs = model.generate(
        **inputs,
        max_new_tokens=cfg.max_new_tokens,
        do_sample=True,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        num_return_sequences=cfg.G,
        return_dict_in_generate=True,
        output_scores=True,
    )

    sequences = outputs.sequences  # (G, prompt_len + gen_len)
    scores = outputs.scores  # tuple of (G, vocab_size) — one per generated token

    trajectories: list[Trajectory] = []
    p_hash = prompt_hash(prompt)

    for i in range(cfg.G):
        token_log_probs: list[float] = []
        for t, score_t in enumerate(scores):
            log_probs_t = score_t[i].log_softmax(dim=-1)
            token_id = sequences[i, input_len + t]
            token_log_probs.append(log_probs_t[token_id].item())

        completion = tokenizer.decode(
            sequences[i, input_len:], skip_special_tokens=True
        )

        trajectories.append(
            Trajectory(
                prompt_hash=p_hash,
                prompt=prompt,
                completion=completion,
                token_log_probs=token_log_probs,
                token_log_probs_train=token_log_probs,  # identical for dense
                weight_version=-1,  # filled below
            )
        )

    return trajectories


def maybe_sync_weights(
    model,
    cfg: NanoSlimeConfig,
    current_version: int,
    device: torch.device,
) -> int:
    latest = get_latest_version(cfg)
    if latest > current_version:
        loaded = load_checkpoint(model, cfg, version=latest, device=str(device))
        if loaded >= 0:
            log.info("Actor synced weights: v%d → v%d", current_version, loaded)
            return loaded
    return current_version


def run_actor(cfg: NanoSlimeConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Loading model %s on %s", cfg.model_name_or_path, device)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name_or_path, torch_dtype=torch.bfloat16
    ).to(device)
    model.eval()

    weight_version = get_latest_version(cfg)
    if weight_version >= 0:
        load_checkpoint(model, cfg, version=weight_version, device=str(device))
    else:
        weight_version = 0

    r = get_redis(cfg)
    ensure_consumer_group(r, cfg.pending_eval_stream, cfg.consumer_group)

    log.info("Actor loop started (G=%d, sync_interval=%d)", cfg.G, cfg.sync_interval)
    batch_count = 0

    for prompt in _prompt_iterator(r, cfg):
        trajectories = generate_group(model, tokenizer, prompt, cfg, device)
        for t in trajectories:
            t.weight_version = weight_version

        stream_push_batch(r, cfg.pending_eval_stream, trajectories)
        batch_count += 1
        log.debug("Generated %d trajectories for prompt %.40s…", cfg.G, prompt)

        if batch_count % cfg.sync_interval == 0:
            weight_version = maybe_sync_weights(model, cfg, weight_version, device)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="nano-slime Actor")
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--redis_url", default="redis://localhost:6379")
    parser.add_argument("--G", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--sync_interval", type=int, default=1)
    parser.add_argument("--weight_checkpoint_path", default="./checkpoints")
    args = parser.parse_args()

    cfg = NanoSlimeConfig(
        model_name_or_path=args.model_name_or_path,
        redis_url=args.redis_url,
        G=args.G,
        max_new_tokens=args.max_new_tokens,
        sync_interval=args.sync_interval,
        weight_checkpoint_path=args.weight_checkpoint_path,
    )
    run_actor(cfg)


if __name__ == "__main__":
    main()
