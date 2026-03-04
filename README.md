# nano-slime

A minimal, dependency-light replication of the GLM-5 asynchronous reinforcement
learning infrastructure (the "Slime" framework), adapted for GRPO.

nano-slime implements **GLM-5 Equation 1** exactly: Zero-KL,
IcePop-masked, asymmetrically-clipped Group Relative Policy Optimization.
It decouples LLM generation from environment execution using Redis, so GPUs
never idle waiting for slow sandboxes.

See [DESIGN.md](DESIGN.md) for the full technical specification.

## Architecture

```
Actor (GPU)  →  Redis  →  Env Workers (CPU/Docker)  →  Redis  →  Replay Buffer  →  Redis  →  Trainer (GPU)
```

Four independent processes communicate through Redis Streams:

| Process | Role | Hardware |
|---|---|---|
| **Actor** | Generates G completions per prompt, attaches log-probs + weight version | GPU |
| **Worker** | Executes completions in Docker sandboxes, computes scalar reward | CPU |
| **Buffer** | Filters stale/crashed trajectories, groups by prompt, dispatches | CPU |
| **Trainer** | Computes GRPO loss (Eq. 1), updates weights, broadcasts checkpoint | GPU |

## Prerequisites

- **Python** ≥ 3.10
- **Redis** — message broker between pipeline stages
- **Docker** — sandbox execution for environment evaluation
- **CUDA GPU** — for generation and training (CPU fallback supported)

## Quick Start

### Install

```bash
pip install -e .
```

### Run the Benchmark

Compares synchronous (GPU idles during eval) vs asynchronous (full nano-slime
pipeline via Redis, eval overlaps with generation).

```bash
# Start Redis
docker run -d -p 6379:6379 --name redis redis:alpine

# With Docker evaluation (realistic latency)
python -m benchmarks.run --n_steps 5 --G 4 --max_new_tokens 128

# Dry-run mode (subprocess eval, no Docker)
python -m benchmarks.run --n_steps 5 --G 4 --dry-run
```

### Run as Separate Processes

After `pip install -e .`, the four pipeline stages are available as CLI commands:

```bash
# Terminal 1: Trainer
nano-slime-trainer --model_name_or_path Qwen/Qwen2.5-0.5B

# Terminal 2: Actor
nano-slime-actor --model_name_or_path Qwen/Qwen2.5-0.5B

# Terminal 3: Workers
nano-slime-worker --num_env_workers 16

# Terminal 4: Buffer
nano-slime-buffer --G 8
```

### Run Tests

```bash
python -m pytest tests/ -v
```

## Configuration

All parameters are set via CLI flags or the `NanoSlimeConfig` dataclass.
Key settings:

| Parameter | Default | What it controls |
|---|---|---|
| `G` | 8 | Completions per prompt (group size) |
| `eps_low` / `eps_high` | 0.2 / 0.28 | Asymmetric clip bounds |
| `max_trajectory_age` | 2 | Staleness filter threshold (training steps) |
| `is_moe` | False | Enable IcePop MoE masking |
| `icepop_beta` | 5.0 | IcePop ratio bounds (only if `is_moe`) |
| `learning_rate` | 1e-6 | Trainer optimizer LR |
| `sync_interval` | 1 | Actor weight refresh frequency |

## Key Differences from Official slime

| Official slime | nano-slime |
|---|---|
| Megatron-LM for training | Vanilla PyTorch + HuggingFace Transformers |
| SGLang + sgl-router for inference | Any HF-compatible model / vLLM |
| Ray for orchestration | Redis Streams |
| Multi-cluster tensor parallelism | Single-node (1-8 GPUs) |
| ~4500 stars, 120+ contributors | ~500 lines of core logic |

## Project Structure

```
nano_slime/
    __init__.py  Package root + version
    config.py    Flat config dataclass
    actor.py     Generation loop
    worker.py    Docker sandbox execution
    buffer.py    Staleness/crash filtering + group aggregation
    trainer.py   GRPO training loop
    loss.py      GLM-5 Equation 1 implementation
    utils.py     Redis helpers, weight I/O, Trajectory schema
sandbox/
    Dockerfile   Base sandbox image
benchmarks/
    run.py       Sync vs async pipeline benchmark
tests/
    test_loss.py Unit tests for GRPO loss
```

## References

- [GLM-5 Technical Report](https://arxiv.org/abs/2602.15763) (arXiv 2602.15763)
- [THUDM/slime](https://github.com/THUDM/slime) — official slime framework
- [IcePop: Stabilizing RL in MoE Models](https://www.emergentmind.com/topics/icepop) (Ring-1T)
- [DeepSeek GRPO](https://arxiv.org/abs/2402.03300) — Group Relative Policy Optimization

## License

[MIT](LICENSE)
