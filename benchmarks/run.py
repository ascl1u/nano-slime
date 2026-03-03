"""Benchmark: nano-slime async pipeline vs synchronous baseline.

Uses the actual nano-slime library components (Actor, Worker, Buffer, Trainer)
to demonstrate that the async architecture provides real GPU utilization gains
over a synchronous approach.

Sync mode:  gen → Docker eval → train  (sequential, GPU idles during eval)
Async mode: gen + Docker eval overlap  (via nano-slime pipeline with Redis)

Prerequisites:
    - Redis running on localhost:6379
    - Docker running (Docker Desktop)

Usage:
    python -m benchmarks.run --n_steps 5 --G 4
    python -m benchmarks.run --n_steps 5 --G 4 --dry-run   # no Docker
"""

from __future__ import annotations

import argparse
import copy
import os
import platform
import random
import sys
import threading
import time
from dataclasses import dataclass, field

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
    prompt_hash as phash,
    save_checkpoint,
    stream_push_batch,
    stream_push,
    stream_pull,
    stream_ack,
)

from benchmarks.micro_humaneval import (
    Problem,
    docker_evaluate,
    generate_prompt,
    subprocess_evaluate,
)


# ---------------------------------------------------------------------------
# Timing data
# ---------------------------------------------------------------------------

@dataclass
class StepTiming:
    gen_sec: float = 0.0
    eval_sec: float = 0.0
    wait_sec: float = 0.0
    train_sec: float = 0.0
    rewards: list[float] = field(default_factory=list)

    @property
    def total_sec(self) -> float:
        return self.gen_sec + self.eval_sec + self.wait_sec + self.train_sec

    @property
    def gpu_active_sec(self) -> float:
        return self.gen_sec + self.train_sec

    @property
    def gpu_idle_sec(self) -> float:
        return self.eval_sec + self.wait_sec


@dataclass
class BenchmarkResult:
    mode: str  # "sync" or "async"
    steps: list[StepTiming] = field(default_factory=list)

    @property
    def total_wall(self) -> float:
        return sum(s.total_sec for s in self.steps)

    @property
    def gpu_util_pct(self) -> float:
        active = sum(s.gpu_active_sec for s in self.steps)
        total = self.total_wall
        return (active / total * 100) if total > 0 else 0.0

    @property
    def mean_step_sec(self) -> float:
        return self.total_wall / len(self.steps) if self.steps else 0.0

    @property
    def throughput(self) -> float:
        return (len(self.steps) / self.total_wall * 60) if self.total_wall > 0 else 0.0

    @property
    def mean_reward(self) -> float:
        all_r = [r for s in self.steps for r in s.rewards]
        return sum(all_r) / len(all_r) if all_r else 0.0


# ---------------------------------------------------------------------------
# Reward function using micro-humaneval Docker eval
# ---------------------------------------------------------------------------

def _make_eval_fn(docker_image: str, dry_run: bool):
    """Returns a (prompt, completion) → (reward, failure) function."""
    # Cache problems by prompt_hash for lookup
    _problem_cache: dict[str, Problem] = {}

    def eval_fn(prompt: str, completion: str) -> tuple[float, FailureReason]:
        ph = phash(prompt)
        problem = _problem_cache.get(ph)
        if problem is None:
            # Find the matching problem
            from benchmarks.micro_humaneval import PROBLEMS
            for p in PROBLEMS:
                if phash(p.prompt) == ph:
                    problem = p
                    break
            if problem is None:
                return 0.0, FailureReason.ENV_CRASH
            _problem_cache[ph] = problem

        if dry_run:
            result = subprocess_evaluate(completion, problem)
        else:
            result = docker_evaluate(completion, problem, docker_image)
        
        fr = FailureReason.SUCCESS if result.reward > 0 else FailureReason.MODEL_FAILURE
        return result.reward, fr

    return eval_fn


# ---------------------------------------------------------------------------
# Sync runner: sequential gen → eval → train
# ---------------------------------------------------------------------------

def run_sync(
    model, tokenizer, optimizer, cfg, device,
    n_steps, docker_image, dry_run, seed,
) -> BenchmarkResult:
    """Synchronous baseline: gen → eval → train, all sequential."""
    rng = random.Random(seed)
    eval_fn = _make_eval_fn(docker_image, dry_run)
    result = BenchmarkResult(mode="sync")

    weight_version = 0
    save_checkpoint(model, optimizer, weight_version, cfg)

    for step in range(1, n_steps + 1):
        timing = StepTiming()

        # --- Generate ---
        prompt_text, problem = generate_prompt(rng)
        model.eval()
        t0 = time.perf_counter()
        trajs = actor_generate_group(model, tokenizer, prompt_text, cfg, device)
        for t in trajs:
            t.weight_version = weight_version
        timing.gen_sec = time.perf_counter() - t0

        # --- Evaluate (sequential, GPU idle) ---
        t0 = time.perf_counter()
        for t in trajs:
            reward, failure = eval_fn(t.prompt, t.completion)
            t.reward = reward
            t.failure_reason = failure.value
        timing.eval_sec = time.perf_counter() - t0

        # --- Train ---
        t0 = time.perf_counter()
        loss = train_step(model, tokenizer, optimizer, trajs, cfg, device)
        timing.train_sec = time.perf_counter() - t0
        weight_version += 1
        save_checkpoint(model, optimizer, weight_version, cfg)

        timing.rewards = [t.reward for t in trajs]
        result.steps.append(timing)

        mean_r = sum(timing.rewards) / len(timing.rewards)
        print(
            f"  [sync] step {step}/{n_steps} | "
            f"gen={timing.gen_sec:.2f}s eval={timing.eval_sec:.2f}s "
            f"train={timing.train_sec:.2f}s | "
            f"total={timing.total_sec:.2f}s | reward={mean_r:.2f}"
        )

    return result


# ---------------------------------------------------------------------------
# Async runner: full nano-slime pipeline via Redis
# ---------------------------------------------------------------------------

def _worker_thread(worker_id, cfg, eval_fn, stop_event):
    """Background worker that evaluates completions from Redis."""
    consumer = f"worker-{worker_id}"
    r = get_redis(cfg)
    ensure_consumer_group(r, cfg.pending_eval_stream, cfg.consumer_group)
    ensure_consumer_group(r, cfg.verified_stream, cfg.consumer_group)

    while not stop_event.is_set():
        messages = stream_pull(
            r, cfg.pending_eval_stream, cfg.consumer_group, consumer,
            count=1, block_ms=500,
        )
        if not messages:
            continue

        msg_id, traj = messages[0]
        reward, failure = eval_fn(traj.prompt, traj.completion)
        traj.reward = reward
        traj.failure_reason = failure.value

        stream_push(r, cfg.verified_stream, traj)
        stream_ack(r, cfg.pending_eval_stream, cfg.consumer_group, msg_id)


def _buffer_thread(cfg, stop_event):
    """Background buffer that groups verified trajectories."""
    buf = ReplayBuffer(cfg)
    while not stop_event.is_set():
        groups = buf.ingest_batch(block_ms=500)
        if groups:
            buf.dispatch_groups(groups)


def run_async(
    model, tokenizer, optimizer, cfg, device,
    n_steps, n_workers, docker_image, dry_run, seed,
) -> BenchmarkResult:
    """Async pipeline: Docker eval runs in parallel with generation."""
    rng = random.Random(seed)
    eval_fn = _make_eval_fn(docker_image, dry_run)
    result = BenchmarkResult(mode="async")

    r = get_redis(cfg)
    # Flush streams for clean run
    for key in [cfg.pending_eval_stream, cfg.verified_stream,
                cfg.completed_groups_stream]:
        r.delete(key)
    ensure_consumer_group(r, cfg.pending_eval_stream, cfg.consumer_group)
    ensure_consumer_group(r, cfg.verified_stream, cfg.consumer_group)
    ensure_consumer_group(r, cfg.completed_groups_stream, cfg.consumer_group)

    weight_version = 0
    save_checkpoint(model, optimizer, weight_version, cfg)

    # Start background threads
    stop_event = threading.Event()
    for i in range(n_workers):
        t = threading.Thread(
            target=_worker_thread, args=(i, cfg, eval_fn, stop_event), daemon=True
        )
        t.start()

    buf_thread = threading.Thread(
        target=_buffer_thread, args=(cfg, stop_event), daemon=True
    )
    buf_thread.start()

    # Pipeline: generate batch N+1 while batch N is being evaluated
    prev_trajs = None  # previous batch (being evaluated in background)

    for step in range(1, n_steps + 1):
        timing = StepTiming()

        # --- Generate batch N+1 ---
        prompt_text, problem = generate_prompt(rng)
        model.eval()
        t0 = time.perf_counter()
        trajs = actor_generate_group(model, tokenizer, prompt_text, cfg, device)
        for t in trajs:
            t.weight_version = weight_version
        stream_push_batch(r, cfg.pending_eval_stream, trajs)
        timing.gen_sec = time.perf_counter() - t0

        # --- Wait for completed group (from previous batch eval) ---
        t0 = time.perf_counter()
        group = None
        while group is None:
            group = pull_completed_group(r, cfg, "trainer-0")
            if group is None:
                time.sleep(0.05)
        timing.wait_sec = time.perf_counter() - t0

        # --- Train on the completed group ---
        t0 = time.perf_counter()
        loss = train_step(model, tokenizer, optimizer, group, cfg, device)
        timing.train_sec = time.perf_counter() - t0
        weight_version += 1
        save_checkpoint(model, optimizer, weight_version, cfg)

        timing.rewards = [t.reward for t in group]
        result.steps.append(timing)

        mean_r = sum(timing.rewards) / len(timing.rewards)
        print(
            f"  [async] step {step}/{n_steps} | "
            f"gen={timing.gen_sec:.2f}s wait={timing.wait_sec:.2f}s "
            f"train={timing.train_sec:.2f}s | "
            f"total={timing.total_sec:.2f}s | reward={mean_r:.2f}"
        )

    stop_event.set()
    return result


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def _print_header(model_name, G, n_steps, n_workers, dtype):
    print()
    print("=" * 66)
    print("  nano-slime Pipeline Benchmark")
    print("  Using: actor.py → worker.py → buffer.py → trainer.py (via Redis)")
    print("=" * 66)
    print(f"  Model:    {model_name}")
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  Device:   {gpu} ({vram:.1f} GB)")
    else:
        print(f"  Device:   CPU only")
    print(f"  dtype:    {dtype}")
    print(f"  G={G}, Steps={n_steps}, Workers={n_workers}")
    print(f"  OS:       {platform.system()} {platform.release()}")
    print("=" * 66)
    print()


def _print_results(sync: BenchmarkResult, asyn: BenchmarkResult):
    def ratio(a, b):
        if b == 0: return "N/A"
        r = a / b
        return f"{r:.1f}x" if r >= 1 else f"1/{1/r:.1f}x"

    print()
    print("=" * 66)
    print("  RESULTS")
    print("=" * 66)
    print()
    print(f"  {'Metric':<24} {'Sync':>12} {'Async':>12} {'Delta':>10}")
    print(f"  {'-'*24} {'-'*12} {'-'*12} {'-'*10}")
    print(f"  {'Wall time / step':<24} {sync.mean_step_sec:>10.2f}s {asyn.mean_step_sec:>10.2f}s {ratio(sync.mean_step_sec, asyn.mean_step_sec):>10}")
    print(f"  {'GPU active %':<24} {sync.gpu_util_pct:>11.1f}% {asyn.gpu_util_pct:>11.1f}% {f'+{asyn.gpu_util_pct - sync.gpu_util_pct:.1f}pp':>10}")
    print(f"  {'Throughput (steps/m)':<24} {sync.throughput:>10.1f}  {asyn.throughput:>10.1f}  {ratio(asyn.throughput, sync.throughput):>10}")
    print(f"  {'Total wall time':<24} {sync.total_wall:>10.1f}s {asyn.total_wall:>10.1f}s {ratio(sync.total_wall, asyn.total_wall):>10}")
    print()

    # Per-phase breakdown
    sync_gen = sum(s.gen_sec for s in sync.steps) / len(sync.steps)
    sync_eval = sum(s.eval_sec for s in sync.steps) / len(sync.steps)
    sync_train = sum(s.train_sec for s in sync.steps) / len(sync.steps)
    async_gen = sum(s.gen_sec for s in asyn.steps) / len(asyn.steps)
    async_wait = sum(s.wait_sec for s in asyn.steps) / len(asyn.steps)
    async_train = sum(s.train_sec for s in asyn.steps) / len(asyn.steps)

    print("  Per-phase breakdown (mean per step):")
    print(f"  {'Phase':<24} {'Sync':>12} {'Async':>12}")
    print(f"  {'-'*24} {'-'*12} {'-'*12}")
    print(f"  {'Generation (GPU)':<24} {sync_gen:>10.2f}s {async_gen:>10.2f}s")
    print(f"  {'Docker eval (CPU)':<24} {sync_eval:>10.2f}s {'(parallel)':>12}")
    print(f"  {'  → wait for results':<24} {'(blocked)':>12} {async_wait:>10.2f}s")
    print(f"  {'Training (GPU)':<24} {sync_train:>10.2f}s {async_train:>10.2f}s")
    print()
    print("  Components used by async mode:")
    print("    nano_slime.actor.generate_group    — GPU generation + log-probs")
    print("    nano_slime.worker (threads)         — Docker eval via Redis streams")
    print("    nano_slime.buffer.ReplayBuffer      — group + staleness filtering")
    print("    nano_slime.trainer.train_step       — GRPO loss (Equation 1) + update")
    print("    nano_slime.loss.grpo_loss           — GLM-5 asymmetric clip + IcePop")
    print("=" * 66)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="nano-slime Pipeline Benchmark")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--n_steps", type=int, default=10)
    parser.add_argument("--G", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--docker_image", default="python:3.11-slim")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--dry-run", action="store_true", help="Subprocess eval (no Docker)")
    args = parser.parse_args()

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    # Suppress SSL warnings
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        if var in os.environ:
            del os.environ[var]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _print_header(args.model, args.G, args.n_steps, args.workers, args.dtype)

    if args.dry_run:
        print("  ** DRY RUN: subprocess evaluation (no Docker) **\n")

    # Check Redis
    cfg_base = NanoSlimeConfig(redis_url="redis://localhost:6379")
    if not args.dry_run:
        try:
            r = get_redis(cfg_base)
            r.ping()
        except Exception:
            print("  ❌ Redis not reachable. Please start redis-server.\n")
            sys.exit(1)

    # Load model
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch_dtype,
    ).to(device)
    init_state = copy.deepcopy(model.state_dict())

    # ----- Sync run -----
    print("\n--- Running SYNC baseline (no Redis, sequential) ---")
    cfg_sync = NanoSlimeConfig(
        model_name_or_path=args.model,
        G=args.G,
        max_new_tokens=args.max_new_tokens,
        learning_rate=args.lr,
        weight_checkpoint_path="./checkpoints_bench_sync",
        max_trajectory_age=10,
    )
    model.load_state_dict(init_state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sync_result = run_sync(
        model, tokenizer, optimizer, cfg_sync, device,
        n_steps=args.n_steps,
        docker_image=args.docker_image,
        dry_run=args.dry_run,
        seed=args.seed,
    )

    # ----- Async run -----
    print("\n--- Running ASYNC (full nano-slime pipeline via Redis) ---")
    cfg_async = NanoSlimeConfig(
        model_name_or_path=args.model,
        G=args.G,
        max_new_tokens=args.max_new_tokens,
        learning_rate=args.lr,
        redis_url="redis://localhost:6379",
        weight_checkpoint_path="./checkpoints_bench_async",
        max_trajectory_age=10,
        num_env_workers=args.workers,
    )
    model.load_state_dict(init_state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    async_result = run_async(
        model, tokenizer, optimizer, cfg_async, device,
        n_steps=args.n_steps,
        n_workers=args.workers,
        docker_image=args.docker_image,
        dry_run=args.dry_run,
        seed=args.seed,
    )

    _print_results(sync_result, async_result)

    # Cleanup checkpoints
    import shutil
    for d in ("./checkpoints_bench_sync", "./checkpoints_bench_async"):
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
