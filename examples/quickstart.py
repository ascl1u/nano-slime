"""nano-slime quickstart: full pipeline in one command.

Demonstrates the complete Actor → Worker → Buffer → Trainer pipeline
using all nano-slime components over Redis.  Runs a "keyword echo" task
where the model learns to include a target word in its output.

Prerequisites:
    redis-server running on localhost:6379

Usage:
    python examples/quickstart.py
    python examples/quickstart.py --model HuggingFaceTB/SmolLM2-135M --n_steps 20
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nano_slime.actor import generate_group as actor_generate_group
from nano_slime.buffer import ReplayBuffer
from nano_slime.config import NanoSlimeConfig
from nano_slime.trainer import train_step, pull_completed_group
from nano_slime.utils import (
    FailureReason,
    Trajectory,
    ensure_consumer_group,
    get_redis,
    prompt_hash,
    save_checkpoint,
    stream_push_batch,
)
from nano_slime.worker import worker_loop

log = logging.getLogger("quickstart")

# ---------------------------------------------------------------------------
# Task: Keyword Echo
# ---------------------------------------------------------------------------

PROMPTS = [
    ("Write a sentence that includes the word 'apple': ", "apple"),
    ("Write a sentence containing the word 'river': ", "river"),
    ("Say something about the word 'music': ", "music"),
    ("Mention the word 'garden' in your response: ", "garden"),
    ("Include the word 'blue' in a short sentence: ", "blue"),
    ("Write something with the word 'happy': ", "happy"),
    ("Generate a sentence using the word 'star': ", "star"),
    ("Include 'ocean' in your response: ", "ocean"),
    ("Write a phrase containing 'light': ", "light"),
    ("Say something with the word 'forest': ", "forest"),
    ("Use the word 'golden' in a sentence: ", "golden"),
    ("Mention 'silver' in your reply: ", "silver"),
    ("Include the word 'mountain' in a sentence: ", "mountain"),
    ("Write something containing 'rain': ", "rain"),
    ("Generate text with the word 'dream': ", "dream"),
    ("Include 'stone' in your response: ", "stone"),
    ("Write a sentence with the word 'fire': ", "fire"),
    ("Say something using the word 'wind': ", "wind"),
    ("Include the word 'earth' in a sentence: ", "earth"),
    ("Write a sentence mentioning 'cloud': ", "cloud"),
]

# Maps prompt_hash → target keyword for reward computation
_TARGETS: dict[str, str] = {}


def _init_targets():
    global _TARGETS
    for prompt_text, keyword in PROMPTS:
        _TARGETS[prompt_hash(prompt_text)] = keyword


def keyword_reward_fn(prompt_text: str, completion: str) -> tuple[float, FailureReason]:
    """Reward = 1.0 if the target keyword appears in the completion."""
    ph = prompt_hash(prompt_text)
    target = _TARGETS.get(ph, "")
    if target and target.lower() in completion.lower():
        return 1.0, FailureReason.SUCCESS
    return 0.0, FailureReason.MODEL_FAILURE


# ---------------------------------------------------------------------------
# Background thread: Buffer loop
# ---------------------------------------------------------------------------

def _buffer_loop(cfg: NanoSlimeConfig, stop_event: threading.Event):
    buf = ReplayBuffer(cfg)
    while not stop_event.is_set():
        groups = buf.ingest_batch(block_ms=1000)
        if groups:
            buf.dispatch_groups(groups)


# ---------------------------------------------------------------------------
# Background thread: Worker loop (wraps nano_slime.worker)
# ---------------------------------------------------------------------------

def _worker_thread(worker_id: int, cfg: NanoSlimeConfig, stop_event: threading.Event):
    """Runs a single environment worker until stop_event is set."""
    consumer = f"worker-{worker_id}"
    r = get_redis(cfg)
    ensure_consumer_group(r, cfg.pending_eval_stream, cfg.consumer_group)
    ensure_consumer_group(r, cfg.verified_stream, cfg.consumer_group)

    from nano_slime.utils import stream_pull, stream_ack, stream_push

    while not stop_event.is_set():
        messages = stream_pull(
            r, cfg.pending_eval_stream, cfg.consumer_group, consumer,
            count=1, block_ms=1000,
        )
        if not messages:
            continue

        msg_id, traj = messages[0]
        reward, failure = keyword_reward_fn(traj.prompt, traj.completion)
        traj.reward = reward
        traj.failure_reason = failure.value

        stream_push(r, cfg.verified_stream, traj)
        stream_ack(r, cfg.pending_eval_stream, cfg.consumer_group, msg_id)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run(
    model_name: str = "HuggingFaceTB/SmolLM2-135M",
    n_steps: int = 20,
    G: int = 4,
    max_new_tokens: int = 64,
    num_workers: int = 4,
    learning_rate: float = 5e-5,
    redis_url: str = "redis://localhost:6379",
    seed: int = 42,
):
    _init_targets()

    cfg = NanoSlimeConfig(
        model_name_or_path=model_name,
        G=G,
        max_new_tokens=max_new_tokens,
        learning_rate=learning_rate,
        redis_url=redis_url,
        num_env_workers=num_workers,
        max_trajectory_age=5,  # lenient for demo
        weight_checkpoint_path="./checkpoints_quickstart",
    )

    # ---- Check Redis ----
    try:
        r = get_redis(cfg)
        r.ping()
    except Exception as e:
        print(f"\n  ❌ Cannot connect to Redis at {redis_url}")
        print(f"     Error: {e}")
        print(f"     Please start Redis first: redis-server\n")
        sys.exit(1)

    # ---- Flush old state ----
    for key in [cfg.pending_eval_stream, cfg.verified_stream,
                cfg.completed_groups_stream, "prompts"]:
        r.delete(key)

    # ---- Load model ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  nano-slime Quickstart")
    print(f"  Model:    {model_name}")
    print(f"  Device:   {device}")
    print(f"  G={G}, Steps={n_steps}, Workers={num_workers}")
    print(f"  Task:     Keyword Echo (learn to include target word)")
    print()
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    weight_version = 0
    save_checkpoint(model, optimizer, weight_version, cfg)

    # ---- Ensure consumer groups ----
    ensure_consumer_group(r, cfg.pending_eval_stream, cfg.consumer_group)
    ensure_consumer_group(r, cfg.verified_stream, cfg.consumer_group)
    ensure_consumer_group(r, cfg.completed_groups_stream, cfg.consumer_group)

    # ---- Start background threads ----
    stop_event = threading.Event()

    # Workers
    for i in range(num_workers):
        t = threading.Thread(target=_worker_thread, args=(i, cfg, stop_event), daemon=True)
        t.start()

    # Buffer
    buffer_thread = threading.Thread(target=_buffer_loop, args=(cfg, stop_event), daemon=True)
    buffer_thread.start()

    print(f"Pipeline started: {num_workers} workers + buffer running in background\n")

    # ---- Main loop: Actor → (wait for group) → Trainer ----
    import random
    rng = random.Random(seed)
    all_rewards: list[float] = []

    print(f"  {'Step':>6}  {'Loss':>10}  {'MeanReward':>12}  {'StepRewards'}")
    print(f"  {'─'*6}  {'─'*10}  {'─'*12}  {'─'*30}")

    try:
        for step in range(1, n_steps + 1):
            # Pick a random prompt
            prompt_text, keyword = rng.choice(PROMPTS)

            # ---- Actor: generate G completions ----
            model.eval()
            trajs = actor_generate_group(model, tokenizer, prompt_text, cfg, device)
            for t in trajs:
                t.weight_version = weight_version
            stream_push_batch(r, cfg.pending_eval_stream, trajs)

            # ---- Wait for completed group from Buffer ----
            group = None
            wait_start = time.time()
            while group is None:
                group = pull_completed_group(r, cfg, "trainer-0")
                if group is None and (time.time() - wait_start) > 60:
                    print("  ⚠  Timeout waiting for completed group (60s)")
                    break
                if group is None:
                    time.sleep(0.05)

            if group is None:
                continue

            # ---- Trainer: compute loss and update ----
            loss_val = train_step(model, tokenizer, optimizer, group, cfg, device)
            weight_version += 1
            save_checkpoint(model, optimizer, weight_version, cfg)

            rewards = [t.reward for t in group]
            mean_r = sum(rewards) / len(rewards)
            all_rewards.append(mean_r)

            reward_str = str([int(r) for r in rewards])
            print(f"  {step:>6}  {loss_val:>10.4f}  {mean_r:>12.2f}  {reward_str}")

    except KeyboardInterrupt:
        print("\n  Interrupted by user")
    finally:
        stop_event.set()

    # ---- Summary ----
    print()
    if all_rewards:
        first_half = all_rewards[:len(all_rewards)//2] or [0]
        second_half = all_rewards[len(all_rewards)//2:] or [0]
        print(f"  First half avg reward:  {sum(first_half)/len(first_half):.3f}")
        print(f"  Second half avg reward: {sum(second_half)/len(second_half):.3f}")
        if sum(second_half)/len(second_half) > sum(first_half)/len(first_half):
            print(f"  ✅ Reward improved — the pipeline is learning!")
        else:
            print(f"  ℹ  Reward didn't improve (expected with 135M model + small steps)")
    print()

    # Cleanup
    import shutil
    if os.path.exists("./checkpoints_quickstart"):
        shutil.rmtree("./checkpoints_quickstart", ignore_errors=True)


def main():
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="nano-slime quickstart")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--n_steps", type=int, default=20)
    parser.add_argument("--G", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--redis_url", default="redis://localhost:6379")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run(
        model_name=args.model,
        n_steps=args.n_steps,
        G=args.G,
        max_new_tokens=args.max_new_tokens,
        num_workers=args.workers,
        learning_rate=args.lr,
        redis_url=args.redis_url,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
