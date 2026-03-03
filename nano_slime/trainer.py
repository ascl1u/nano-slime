"""Trainer Layer — gradient computation and weight broadcast (DESIGN.md Section 2D).

Pulls Completed Groups from the replay buffer, computes group-relative
advantages, evaluates GLM-5 Equation 1 via loss.py, steps the optimizer,
and broadcasts new weights for Actors to sync.

Usage:
    python -m nano_slime.trainer --model_name_or_path <path> [--redis_url ...]
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nano_slime.config import NanoSlimeConfig
from nano_slime.loss import compute_advantages, grpo_loss
from nano_slime.utils import (
    Trajectory,
    ensure_consumer_group,
    get_redis,
    save_checkpoint,
    load_checkpoint,
    get_latest_version,
    stream_ack,
)

log = logging.getLogger("nano_slime.trainer")


def pull_completed_group(r, cfg: NanoSlimeConfig, consumer: str) -> Optional[list[Trajectory]]:
    """Pull one Completed Group from the completed_groups stream.

    Returns None if nothing available within the timeout.
    """
    resp = r.xreadgroup(
        cfg.consumer_group, consumer,
        {cfg.completed_groups_stream: ">"},
        count=1, block=5000,
    )
    if not resp:
        return None

    for _stream, messages in resp:
        for msg_id, fields in messages:
            raw_list = json.loads(fields["data"])
            group = [Trajectory.from_json(s) for s in raw_list]
            r.xack(cfg.completed_groups_stream, cfg.consumer_group, msg_id)
            return group
    return None


def compute_current_log_probs(
    model,
    tokenizer,
    group: list[Trajectory],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward pass to get per-token log-probs under the current policy.

    Returns:
        current_log_probs: (G, T) padded tensor of log pi_theta(y_t | x, y_<t)
        completion_lengths: (G,) number of generated tokens per completion
    """
    G = len(group)

    all_log_probs: list[list[float]] = []
    lengths: list[int] = []

    for traj in group:
        full_text = traj.prompt + traj.completion
        prompt_ids = tokenizer(traj.prompt, return_tensors="pt")["input_ids"]
        full_ids = tokenizer(full_text, return_tensors="pt")["input_ids"].to(device)

        prompt_len = prompt_ids.shape[1]
        completion_len = full_ids.shape[1] - prompt_len
        lengths.append(completion_len)

        with torch.no_grad():
            outputs = model(full_ids)
            logits = outputs.logits  # (1, seq_len, vocab_size)

        # log-probs for completion tokens: logits at positions [prompt_len-1 .. -2]
        # predicting tokens at positions [prompt_len .. -1]
        log_probs = logits[0, prompt_len - 1 : -1, :].log_softmax(dim=-1)
        completion_ids = full_ids[0, prompt_len:]
        token_lps = log_probs[torch.arange(completion_len), completion_ids]
        all_log_probs.append(token_lps.cpu().tolist())

    max_len = max(lengths) if lengths else 0
    padded = torch.zeros(G, max_len)
    for i, lps in enumerate(all_log_probs):
        padded[i, : len(lps)] = torch.tensor(lps)

    return padded.to(device), torch.tensor(lengths, device=device)


def _pad_stored_log_probs(
    group: list[Trajectory],
    field: str,
    max_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Pad stored log-probs from trajectories into a (G, T) tensor."""
    G = len(group)
    padded = torch.zeros(G, max_len, device=device)
    for i, traj in enumerate(group):
        lps = getattr(traj, field)
        t = min(len(lps), max_len)
        padded[i, :t] = torch.tensor(lps[:t], device=device)
    return padded


def train_step(
    model,
    tokenizer,
    optimizer,
    group: list[Trajectory],
    cfg: NanoSlimeConfig,
    device: torch.device,
) -> float:
    """Execute one training step on a Completed Group. Returns the loss value."""
    model.train()

    rewards = torch.tensor([t.reward for t in group], device=device)
    advantages = compute_advantages(rewards, eps=cfg.reward_epsilon)

    # Store advantages back on trajectories (for logging/debugging)
    for i, traj in enumerate(group):
        traj.advantage = advantages[i].item()

    # Forward pass: current policy log-probs (with gradient)
    current_lps, comp_lengths = compute_current_log_probs_with_grad(
        model, tokenizer, group, device,
    )

    max_len = current_lps.shape[1]

    # Old log-probs from trajectories (stored at generation time)
    old_lps_train = _pad_stored_log_probs(group, "token_log_probs_train", max_len, device)
    old_lps_infer = _pad_stored_log_probs(group, "token_log_probs", max_len, device)

    loss = grpo_loss(
        current_log_probs=current_lps,
        old_log_probs_train=old_lps_train,
        old_log_probs_infer=old_lps_infer,
        advantages=advantages,
        completion_lengths=comp_lengths,
        eps_low=cfg.eps_low,
        eps_high=cfg.eps_high,
        icepop_beta=cfg.icepop_beta,
        is_moe=cfg.is_moe,
    )

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    optimizer.step()

    model.eval()
    return loss.item()


def compute_current_log_probs_with_grad(
    model,
    tokenizer,
    group: list[Trajectory],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Like compute_current_log_probs but retains the computation graph for backprop.

    Pads all completions to the same length and returns a differentiable (G, T) tensor.
    """
    G = len(group)

    per_traj_lps: list[torch.Tensor] = []
    lengths: list[int] = []

    for traj in group:
        full_text = traj.prompt + traj.completion
        prompt_ids = tokenizer(traj.prompt, return_tensors="pt")["input_ids"]
        full_ids = tokenizer(full_text, return_tensors="pt")["input_ids"].to(device)

        prompt_len = prompt_ids.shape[1]
        completion_len = full_ids.shape[1] - prompt_len
        lengths.append(completion_len)

        outputs = model(full_ids)
        logits = outputs.logits[0, prompt_len - 1 : -1, :]
        log_probs = logits.log_softmax(dim=-1)
        completion_ids = full_ids[0, prompt_len:]
        token_lps = log_probs[torch.arange(completion_len, device=device), completion_ids]
        per_traj_lps.append(token_lps)

    max_len = max(lengths) if lengths else 0
    padded = torch.zeros(G, max_len, device=device)
    for i, lps in enumerate(per_traj_lps):
        padded[i, : lps.shape[0]] = lps

    return padded, torch.tensor(lengths, device=device)


def run_trainer(cfg: NanoSlimeConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Loading model %s on %s", cfg.model_name_or_path, device)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name_or_path, torch_dtype=torch.bfloat16,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    weight_version = get_latest_version(cfg)
    if weight_version >= 0:
        ckpt_path = cfg.weight_checkpoint_path + f"/weights_v{weight_version}.pt"
        import pathlib
        if pathlib.Path(ckpt_path).exists():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            log.info("Resumed from checkpoint v%d", weight_version)
    else:
        weight_version = 0

    save_checkpoint(model, optimizer, weight_version, cfg)

    r = get_redis(cfg)
    ensure_consumer_group(r, cfg.completed_groups_stream, cfg.consumer_group)

    log.info("Trainer loop started (lr=%.1e, eps_low=%.2f, eps_high=%.2f)",
             cfg.learning_rate, cfg.eps_low, cfg.eps_high)

    step = weight_version
    while True:
        group = pull_completed_group(r, cfg, "trainer-0")
        if group is None:
            continue

        step += 1
        loss_val = train_step(model, tokenizer, optimizer, group, cfg, device)
        save_checkpoint(model, optimizer, step, cfg)

        rewards = [t.reward for t in group]
        log.info(
            "Step %d | loss=%.4f | mean_reward=%.3f | rewards=%s",
            step, loss_val,
            sum(rewards) / len(rewards),
            [round(r, 2) for r in rewards],
        )


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="nano-slime Trainer")
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--redis_url", default="redis://localhost:6379")
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--G", type=int, default=8)
    parser.add_argument("--eps_low", type=float, default=0.2)
    parser.add_argument("--eps_high", type=float, default=0.28)
    parser.add_argument("--is_moe", action="store_true")
    parser.add_argument("--icepop_beta", type=float, default=5.0)
    parser.add_argument("--max_trajectory_age", type=int, default=2)
    parser.add_argument("--weight_checkpoint_path", default="./checkpoints")
    args = parser.parse_args()

    cfg = NanoSlimeConfig(
        model_name_or_path=args.model_name_or_path,
        redis_url=args.redis_url,
        learning_rate=args.learning_rate,
        G=args.G,
        eps_low=args.eps_low,
        eps_high=args.eps_high,
        is_moe=args.is_moe,
        icepop_beta=args.icepop_beta,
        max_trajectory_age=args.max_trajectory_age,
        weight_checkpoint_path=args.weight_checkpoint_path,
    )
    run_trainer(cfg)


if __name__ == "__main__":
    main()
