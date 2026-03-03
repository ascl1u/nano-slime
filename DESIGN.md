# nano-slime: High-Level Design Document

> **Objective.** A 1-to-1 replication of the GLM-5 asynchronous reinforcement learning
> infrastructure, customizable for end developers, without the heavy overhead of
> the full slime implementation (Megatron-LM, SGLang, Ray).

---

## 1  Executive Summary

nano-slime is a minimal, high-performance micro-framework that replicates the
asynchronous RL architecture introduced in the GLM-5 technical report
(arXiv 2602.15763). It implements the **exact loss function** from GLM-5
Equation 1: Zero-KL, IcePop-masked, asymmetrically-clipped GRPO.

By completely decoupling LLM generation (Actors) from slow environment execution
(Docker sandboxes) using a lightweight Redis message broker, nano-slime
eliminates the synchronous bottleneck of standard GRPO. Expensive training GPUs
remain fully saturated while long-horizon agentic rollouts execute on cheap CPU
workers in parallel.

### Why not just use slime?

The official [THUDM/slime](https://github.com/THUDM/slime) framework is an
SGLang-native post-training system designed for production-scale training. It
depends on Megatron-LM for training, SGLang + sgl-router for inference, and Ray
for resource orchestration. While it supports both colocated and decoupled modes,
this dependency stack makes rapid single-node experimentation (e.g., one
researcher with 1-8 GPUs) impractical.

nano-slime follows the minGPT philosophy: distill a production-grade architecture
into a minimal, readable reference implementation that a single developer can
understand, modify, and run in an afternoon.

---

## 2  System Architecture

The system is divided into four fully decoupled layers that scale independently.

```
 ┌─────────────────────────────────────────────────────────────────┐
 │                     PROMPT DATASET                              │
 └──────────────────────────┬──────────────────────────────────────┘
                            │
                            ▼
 ┌──────────────────────────────────────────────────────────────┐
 │  A. ACTOR LAYER  (GPU)                                      │
 │  Generates G completions per prompt.                        │
 │  Attaches: log_probs, weight_version.                       │
 │  Fires trajectories into Redis. Does NOT wait for rewards.  │
 │  Periodically hot-reloads weights from Trainer checkpoint.  │
 └──────────────────────────┬──────────────────────────────────┘
                            │  pending_eval queue
                            ▼
 ┌──────────────────────────────────────────────────────────────┐
 │  B. ENVIRONMENT LAYER  (CPU)                                │
 │  Pool of stateless workers.                                 │
 │  Pulls trajectories, executes in ephemeral Docker sandbox.  │
 │  Computes scalar reward + records failure_reason.           │
 │  Pushes verified trajectory to Redis.                       │
 └──────────────────────────┬──────────────────────────────────┘
                            │  verified_trajectories queue
                            ▼
 ┌──────────────────────────────────────────────────────────────┐
 │  C. ASYNC REPLAY BUFFER  (Redis)                            │
 │  Indexes verified trajectories by prompt_hash.              │
 │  Applies: staleness filter, crash filter.                   │
 │  Once G valid completions collected → Completed Group.      │
 │  Pushes Completed Groups to Trainer queue.                  │
 └──────────────────────────┬──────────────────────────────────┘
                            │  completed_groups queue
                            ▼
 ┌──────────────────────────────────────────────────────────────┐
 │  D. TRAINER LAYER  (GPU)                                    │
 │  Pulls Completed Groups.                                    │
 │  Computes group-relative advantages.                        │
 │  Computes GLM-5 Equation 1 loss.                            │
 │  Steps optimizer, increments weight_version.                │
 │  Writes checkpoint for Actor sync.                          │
 └─────────────────────────────────────────────────────────────┘
```

### 2A  The Actor Layer (Generation)

**Role.** Generate \(G\) completions for a given prompt using the current
inference policy \(\pi^{\text{infer}}_{\theta}\).

**Mechanism.** Actors run in a continuous loop: pull a prompt, generate \(G\)
trajectories via sampling, and immediately push the payload to the
`pending_eval` Redis queue. They never wait for rewards.

**Payload per trajectory:**

| Field | Type | Purpose |
|---|---|---|
| `prompt_hash` | `str` | Groups completions for advantage estimation |
| `prompt` | `str` | The input prompt |
| `completion` | `str` | The generated response |
| `token_log_probs` | `list[float]` | Per-token log \(\pi^{\text{infer}}_{\theta}(y_t \mid x, y_{<t})\) under the generating policy |
| `weight_version` | `int` | The Trainer step at which the Actor's weights were last synced |

**Weight synchronization.** After every `sync_interval` generation batches, the
Actor checks whether a newer checkpoint exists (by comparing `weight_version`
against the latest version on disk / in Redis). If so, it hot-reloads the new
weights. Generation is uninterrupted during this check; the reload only blocks
momentarily for the parameter copy.

**MoE support.** When running a Mixture-of-Experts model, the Actor additionally
computes `token_log_probs_train` — the log-probabilities under the *training*
forward pass (which may differ from inference due to expert routing, dropout,
load-balancing losses). Both `token_log_probs` (inference) and
`token_log_probs_train` (training) are attached to the payload. For dense
models, these are identical and only one copy is stored.

### 2B  The Environment Layer (Execution)

**Role.** Safely execute generated trajectories and calculate a scalar reward.

**Mechanism.** A pool of stateless, CPU-bound worker processes listens to the
`pending_eval` Redis queue. When a trajectory arrives, a worker:

1. Spins up an ephemeral, sandboxed Docker container (or exec's into a warm
   pooled container — see Section 5).
2. Executes the agentic task (Python scripts, Bash commands, tool calls, etc.)
   inside the sandbox.
3. Computes a **scalar reward** \(r_i \in \mathbb{R}\). Common cases include
   binary pass/fail (unit tests), partial credit (fraction of tests passed),
   or any user-defined reward function.
4. Records a **failure_reason** enum: `SUCCESS`, `MODEL_FAILURE`, or
   `ENV_CRASH`. This distinguishes genuine model errors from sandbox
   instability (OOM, timeout, Docker daemon failure).

**Output.** The worker pushes the verified trajectory (original payload + reward
+ failure_reason) to the `verified_trajectories` Redis queue and immediately
picks up the next task.

### 2C  The Async Replay Buffer (Plumbing)

**Role.** Orchestrate the decoupled data flow, filter bad data, and group
trajectories for advantage estimation.

**Mechanism.** Implemented as a Redis-backed aggregation service (can be a
lightweight Python process or integrated into the Trainer). It is the central
nervous system of the system.

**Step-by-step operation:**

1. **Ingest.** Listen for verified trajectories on the `verified_trajectories`
   queue. Index each by its `prompt_hash`.

2. **Staleness filter.** Discard any trajectory where:
   ```
   current_weight_version - trajectory.weight_version > max_trajectory_age
   ```
   This is the primary defense against off-policy drift in asynchronous
   execution. GLM-5 Section 3.2 describes this as discarding trajectories
   where the weight divergence exceeds a threshold \(\tau\). Typical
   `max_trajectory_age`: 1-3 training steps.

3. **Crash filter.** Discard any trajectory where `failure_reason == ENV_CRASH`.
   These reflect sandbox instability, not model capability, and would inject
   noise into training. (GLM-5 Section 3.2: *"we record the failure reason
   for each sample and exclude samples that fail due to environment
   collapse."*)

4. **Group aggregation.** Once \(G\) non-stale, non-crashed trajectories for
   the same `prompt_hash` have accumulated, form a **Completed Group**.

   **Incomplete group handling** (per GLM-5): if crash-filtering removes some
   trajectories from a group:
   - If \(\geq G/2\) valid trajectories remain: **pad** by repeating valid
     samples to fill the group back to \(G\).
   - If \(< G/2\) valid trajectories remain: **drop** the entire group.

5. **Dispatch.** Push the Completed Group to the `completed_groups` queue for
   the Trainer to consume.

### 2D  The Trainer Layer (Optimization)

**Role.** Calculate advantages, compute the GLM-5 loss, and update model weights.

**Mechanism.** The Trainer pulls Completed Groups from the `completed_groups`
queue.

**Step 1 — Advantage estimation (outcome-level GRPO):**

For a Completed Group with \(G\) completions having scalar rewards
\(r_1, \ldots, r_G\):

\[
\hat{A}_i = \frac{r_i - \text{mean}(r_1, \ldots, r_G)}{\text{std}(r_1, \ldots, r_G) + \epsilon}
\]

This is an **outcome-level** advantage: the same \(\hat{A}_i\) applies to every
token in completion \(y_i\). The \(1/|y_i|\) length normalization in the loss
function (below) prevents length bias.

**Step 2 — GLM-5 loss computation (Equation 1):**

\[
\mathcal{L}(\theta) = -\mathbb{E}_{x \sim \mathcal{D},\; \{y_i\}_{i=1}^G \sim \pi^{\text{infer}}_{\theta_{\text{old}}}}
\left[
  \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|}
  \text{pop}(\rho_{i,t},\; 1/\beta,\; \beta)
  \cdot \min\!\Big(
    r_{i,t}\,\hat{A}_i,\;
    \text{clip}(r_{i,t},\; 1 - \epsilon_{\text{low}},\; 1 + \epsilon_{\text{high}})\,\hat{A}_i
  \Big)
\right]
\]

where:

| Symbol | Definition | Notes |
|---|---|---|
| \(\rho_{i,t}\) | \(\frac{\pi^{\text{train}}_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}{\pi^{\text{infer}}_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}\) | **IcePop ratio.** Measures MoE training-inference distribution mismatch. For dense models, \(\rho = 1.0\) everywhere. |
| \(\text{pop}(\rho, lo, hi)\) | \(\rho\) if \(\rho \in [lo, hi]\), else \(0\) | **IcePop masking.** Zeros out the gradient for tokens with extreme train/infer mismatch. No-op when \(\rho = 1\). Typical bounds: \(\beta = 5.0\). |
| \(r_{i,t}\) | \(\frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi^{\text{train}}_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}\) | **Policy ratio.** Standard PPO/GRPO importance ratio between the policy being optimized and the policy at the start of this training step. |
| \(\epsilon_{\text{low}}, \epsilon_{\text{high}}\) | e.g., 0.2, 0.28 | **Asymmetric clip bounds.** GLM-5 uses asymmetric clipping — the upward clip is looser than the downward clip to encourage exploration. |
| \(\hat{A}_i\) | see Step 1 | Outcome-level, group-relative advantage. |
| KL penalty | **None** | **Zero-KL.** No reference model. See Section 5 for trade-off discussion. |

**Dense model simplification.** When `is_moe = False` (the default), the loss
reduces to standard asymmetrically-clipped GRPO with no IcePop masking:

\[
\mathcal{L}(\theta) = -\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|}
\min\!\Big(
  r_{i,t}\,\hat{A}_i,\;
  \text{clip}(r_{i,t},\; 1 - \epsilon_{\text{low}},\; 1 + \epsilon_{\text{high}})\,\hat{A}_i
\Big)
\]

since \(\text{pop}(1.0, 1/\beta, \beta) = 1.0\) for any \(\beta > 1\).

**Step 3 — Optimizer step and weight broadcast:**

1. Call `optimizer.step()`.
2. Increment `weight_version` (a simple integer counter, starting at 0).
3. Write the new checkpoint to the shared weight path (disk or Redis key).
4. The Actors will pick up the new weights on their next sync check.

---

## 3  Core Data Flow (The Trajectory Lifecycle)

```
 Step 1           Step 2              Step 3             Step 4          Step 5
┌────────┐   ┌─────────────┐   ┌──────────────┐   ┌───────────┐   ┌──────────┐
│ Prompt │──▶│ Actor gen G │──▶│ Env workers  │──▶│  Replay   │──▶│ Trainer  │
│Dataset │   │ completions │   │ execute in   │   │  Buffer   │   │ compute  │
│        │   │ + log_probs │   │ Docker, add  │   │ filter +  │   │ loss,    │
│        │   │ + wt_ver    │   │ reward +     │   │ group by  │   │ step,    │
│        │   │             │   │ fail_reason  │   │ prompt    │   │ broadcast│
└────────┘   └─────────────┘   └──────────────┘   └───────────┘   └──────────┘
                  GPU                CPU               Redis            GPU
```

1. **Prompt injection.** A dataset of prompts is loaded and made available to
   Actors (via Redis list, filesystem, or in-memory iterator).

2. **Generation & broadcast.** An Actor pulls a prompt, generates \(G\)
   trajectories with sampling, and fires them into the `pending_eval` queue.
   Each trajectory carries its `token_log_probs` and the Actor's current
   `weight_version`.

3. **Parallel execution.** Environment workers pull from `pending_eval`,
   execute the code/task in isolated Docker containers, compute a scalar
   reward, record the `failure_reason`, and push the verified trajectory to
   `verified_trajectories`.

4. **Aggregation & filtering.** The Replay Buffer groups trajectories by
   `prompt_hash`. It discards stale trajectories (weight version too old) and
   crashed trajectories (environment failure). Once a valid Completed Group of
   \(G\) is formed, it is pushed to the Trainer's `completed_groups` queue.

5. **Gradient update.** The Trainer pulls a Completed Group, computes
   group-relative advantages, evaluates the GLM-5 loss (Equation 1) with
   IcePop masking (MoE) or plain asymmetric clipping (dense), steps the
   optimizer, increments `weight_version`, and writes the new checkpoint.
   Actors hot-reload on their next sync interval.

**The key async property:** Steps 2, 3, 4, and 5 run concurrently and
continuously. The Trainer never idles waiting for slow environments. The
environments never idle waiting for generation. The only synchronization point
is the Replay Buffer accumulating \(G\) completions per prompt — and even this
happens in a streaming fashion as results trickle in.

---

## 4  The Three Stability Mechanisms (Why Async Training Converges)

Asynchronous execution introduces off-policy drift: by the time a trajectory
reaches the Trainer, the policy has moved. GLM-5 addresses this with three
independent, composable mechanisms. nano-slime replicates all three.

### 4.1  Staleness Filtering (Async Safety)

**Problem:** Trajectories generated many training steps ago are sampled from a
distribution far from the current policy. Using them directly biases gradients.

**Mechanism:** The Replay Buffer discards any trajectory where:
```
current_weight_version - trajectory.weight_version > max_trajectory_age
```

**Config:** `max_trajectory_age` (default: 2). Increasing it trades freshness
for throughput (more trajectories survive filtering).

This is a direct replication of GLM-5 Section 3.2, which discards trajectories
where weight divergence \(w' - w_0 > \tau\).

### 4.2  Asymmetric Clipping (Gradient Safety)

**Problem:** Even within non-stale trajectories, the policy ratio
\(r_{i,t} = \pi_\theta / \pi^{\text{train}}_{\theta_{\text{old}}}\) can be
large, causing destructive updates.

**Mechanism:** The standard PPO clip, but with **asymmetric bounds**:
```
clip(r, 1 - eps_low, 1 + eps_high)
```
GLM-5 uses a looser upper clip (\(\epsilon_{\text{high}} > \epsilon_{\text{low}}\))
to encourage exploration while constraining collapse.

**Config:** `eps_low` (default: 0.2), `eps_high` (default: 0.28).

### 4.3  IcePop Token-Level Masking (MoE Safety)

**Problem:** In MoE architectures, expert routing differs between training mode
(with load-balancing auxiliary losses, dropout) and inference mode. This causes
\(\pi^{\text{train}}(y_t | \cdot) \neq \pi^{\text{infer}}(y_t | \cdot)\) even at
the same weights. Over long sequences, this mismatch compounds and destabilizes
RL gradients. (IcePop paper: *"a small leak can sink a great ship."*)

**Mechanism:** For each token, compute the train/infer ratio:
```
rho_{i,t} = pi_train(y_{i,t} | ...) / pi_infer(y_{i,t} | ...)
```
Apply masking: if \(\rho \notin [1/\beta, \beta]\), zero out that token's
gradient contribution entirely.

**Config:** `icepop_beta` (default: 5.0). Only active when `is_moe = True`.

**Dense models.** When `is_moe = False`, the Actor skips the training-mode
forward pass, \(\rho = 1.0\) everywhere, and the `pop()` function is a no-op.
The loss reduces to standard asymmetrically-clipped GRPO. **This is the default
path** and the one most nano-slime users will take.

---

## 5  Strategic Scope & Design Trade-offs

### Zero-KL: No Reference Model

By removing the KL divergence penalty against a reference policy, nano-slime
trades theoretical safety against reward hacking for a **massive reduction in
VRAM requirements** (no need to hold a frozen reference model in memory). This
is the same trade-off GLM-5 makes. It assumes the Environment Layer provides a
highly accurate, hard-to-game reward signal — such as passing unit tests or
deterministic tool-use verification.

### Redis over Ray

nano-slime uses Redis Streams (with consumer groups) instead of Ray to minimize
dependency bloat and setup complexity. This optimizes for single-node rapid
experimentation (e.g., one 8xH100 machine) rather than multi-cluster tensor
parallelism. Redis Streams provide at-least-once delivery semantics via consumer
group acknowledgment (`XACK`), which handles worker crashes gracefully without
complex retry logic.

### Docker Cold-Start Overhead

The ~300ms overhead of spinning up an ephemeral Docker container is deemed
acceptable because nano-slime is explicitly designed for **agentic tasks where
environment execution itself takes tens of seconds to minutes** (SWE-bench
patches, terminal tasks, multi-step tool use). For sub-second environments, a
**warm container pool** (`docker exec` into pre-started containers) is a
straightforward optimization left to the developer.

### Failure Semantics

If an environment worker crashes mid-execution, the unacknowledged trajectory
remains in the Redis consumer group's pending list and can be reclaimed by
another worker (via `XCLAIM` after a timeout). For the simpler case: a lost
trajectory simply means one fewer sample in an eventual group — the padding/
dropping logic in Section 2C handles this gracefully.

---

## 6  Configuration Surface

All behavior is controlled through a single flat config. Sensible defaults
match GLM-5's reported settings where known.

| Parameter | Default | Description |
|---|---|---|
| `G` | 8 | Number of completions per prompt (group size) |
| `eps_low` | 0.2 | Asymmetric clip lower bound |
| `eps_high` | 0.28 | Asymmetric clip upper bound |
| `icepop_beta` | 5.0 | IcePop masking bound (only active if `is_moe=True`) |
| `is_moe` | `False` | Enable IcePop MoE train/infer mismatch correction |
| `max_trajectory_age` | 2 | Max training steps between generation and use |
| `sync_interval` | 1 | Actor checks for new weights every N generation batches |
| `redis_url` | `redis://localhost:6379` | Redis connection string |
| `weight_checkpoint_path` | `./checkpoints/` | Shared path for weight broadcast |
| `docker_image` | `nano-slime-sandbox:latest` | Docker image for environment execution |
| `docker_timeout` | 120 | Max seconds per environment execution |
| `num_env_workers` | 16 | Number of parallel environment worker processes |
| `learning_rate` | 1e-6 | Trainer optimizer learning rate |
| `reward_epsilon` | 1e-8 | Numerical stability for advantage std normalization |

---

## 7  Trajectory Data Schema

A single trajectory flows through the system, accumulating fields at each layer.

```python
@dataclass
class Trajectory:
    # -- Set by Actor (Step 2) --
    prompt_hash: str
    prompt: str
    completion: str
    token_log_probs: list[float]       # log pi_infer(y_t | x, y_<t)
    token_log_probs_train: list[float]  # log pi_train(y_t | ...) [MoE only; same as above for dense]
    weight_version: int

    # -- Set by Environment Worker (Step 3) --
    reward: float                       # scalar reward
    failure_reason: str                 # "SUCCESS" | "MODEL_FAILURE" | "ENV_CRASH"

    # -- Computed by Trainer (Step 5) --
    advantage: float                    # group-relative, outcome-level
```

A **Completed Group** is simply `list[Trajectory]` of length \(G\), all sharing
the same `prompt_hash`, after staleness and crash filtering.

---

## 8  Relation to GLM-5 / slime

| GLM-5 / slime Concept | nano-slime Equivalent |
|---|---|
| SGLang rollout servers | Actor Layer (any HF/vLLM generation backend) |
| Megatron-LM training | Trainer Layer (vanilla PyTorch + HF Transformers) |
| Ray resource orchestration | Redis Streams with consumer groups |
| sgl-router | Redis queue routing by `prompt_hash` |
| Decoupled mode (`--colocate=false`) | Always decoupled (Actor / Trainer are separate loops) |
| Data Buffer module | Async Replay Buffer (Section 2C) |
| IcePop + Zero-KL loss (Equation 1) | Identical loss function (Section 2D) |
| Staleness threshold \(\tau\) | `max_trajectory_age` config parameter |
| Environment crash filtering | `failure_reason` enum + padding/dropping logic |
| Docker-based SWE/terminal environments | Docker sandbox workers (Section 2B) |
| DP-aware routing with consistent hashing | Out of scope (single-node; no DP rank routing needed) |
| Multi-token prediction / DSA | Out of scope (architecture-level; not RL infrastructure) |

---

## 9  File Structure (Target)

```
nano-slime/
├── DESIGN.md              # This document
├── README.md              # Quick-start guide
├── requirements.txt       # torch, transformers, redis, docker
├── nano_slime/
│   ├── __init__.py
│   ├── config.py          # Flat config dataclass (Section 6)
│   ├── actor.py           # Actor loop: generate, attach log_probs, push to Redis
│   ├── worker.py          # Environment worker: pull, Docker exec, push reward
│   ├── buffer.py          # Replay buffer: staleness/crash filter, group aggregation
│   ├── trainer.py         # Trainer loop: pull groups, compute loss (Eq 1), step, broadcast
│   ├── loss.py            # GLM-5 Equation 1: GRPO + IcePop + asymmetric clip
│   └── utils.py           # Redis helpers, weight I/O, prompt hashing
├── sandbox/
│   └── Dockerfile         # Base sandbox image for environment execution
└── examples/
    ├── gsm8k.py           # Math reasoning example (binary reward: correct/incorrect)
    └── swe_bench.py       # Agentic coding example (unit test pass rate reward)
```
