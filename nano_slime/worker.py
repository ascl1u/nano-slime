"""Environment Worker — Docker sandbox execution (DESIGN.md Section 2B).

Stateless, CPU-bound workers that pull trajectories from the pending_eval
stream, execute them inside ephemeral Docker containers, compute a scalar
reward, and push the verified trajectory to the verified_trajectories stream.

The reward function is pluggable: pass a callable via --reward_module or
override `default_reward_fn` for custom scoring logic.

Usage:
    python -m nano_slime.worker --docker_image <image> [--num_env_workers 16]
"""

from __future__ import annotations

import argparse
import importlib
import logging
import multiprocessing as mp
from typing import Callable, Optional

import docker

from nano_slime.config import NanoSlimeConfig
from nano_slime.utils import (
    FailureReason,
    Trajectory,
    ensure_consumer_group,
    get_redis,
    stream_ack,
    stream_pull,
    stream_push,
)

log = logging.getLogger("nano_slime.worker")

RewardFn = Callable[[str, str], tuple[float, FailureReason]]


def default_reward_fn(
    prompt: str,
    completion: str,
    docker_image: str,
    docker_timeout: int = 120,
) -> tuple[float, FailureReason]:
    """Execute completion in a Docker sandbox and return (reward, failure_reason).

    Default implementation: write the completion to a file inside the container,
    run it, and return 1.0 if exit code == 0, else 0.0.
    """
    client = docker.from_env()
    try:
        result = client.containers.run(
            docker_image,
            command=["python", "-c", completion],
            remove=True,
            network_disabled=True,
            mem_limit="512m",
            cpu_period=100000,
            cpu_quota=100000,
            stdout=True,
            stderr=True,
            timeout=docker_timeout,
        )
        return 1.0, FailureReason.SUCCESS
    except docker.errors.ContainerError:
        return 0.0, FailureReason.MODEL_FAILURE
    except (docker.errors.APIError, docker.errors.DockerException) as e:
        log.warning("Environment crash: %s", e)
        return 0.0, FailureReason.ENV_CRASH


def worker_loop(
    worker_id: int,
    cfg: NanoSlimeConfig,
    reward_fn: Optional[RewardFn] = None,
) -> None:
    """Main loop for a single environment worker."""
    consumer = f"worker-{worker_id}"
    r = get_redis(cfg)
    ensure_consumer_group(r, cfg.pending_eval_stream, cfg.consumer_group)
    ensure_consumer_group(r, cfg.verified_stream, cfg.consumer_group)

    log.info("Worker %s started", consumer)

    while True:
        messages = stream_pull(
            r, cfg.pending_eval_stream, cfg.consumer_group, consumer,
            count=1, block_ms=5000,
        )
        if not messages:
            continue

        msg_id, traj = messages[0]

        if reward_fn is not None:
            reward, failure = reward_fn(traj.prompt, traj.completion)
        else:
            reward, failure = default_reward_fn(
                traj.prompt, traj.completion,
                cfg.docker_image, cfg.docker_timeout,
            )

        traj.reward = reward
        traj.failure_reason = failure.value if isinstance(failure, FailureReason) else failure

        stream_push(r, cfg.verified_stream, traj)
        stream_ack(r, cfg.pending_eval_stream, cfg.consumer_group, msg_id)

        log.debug(
            "Worker %s processed %.40s… → reward=%.2f failure=%s",
            consumer, traj.prompt, traj.reward, traj.failure_reason,
        )


def run_workers(cfg: NanoSlimeConfig, reward_fn: Optional[RewardFn] = None) -> None:
    """Spawn num_env_workers processes."""
    if cfg.num_env_workers == 1:
        worker_loop(0, cfg, reward_fn)
        return

    def _entry(args: tuple) -> None:
        worker_id, cfg_ = args
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
        worker_loop(worker_id, cfg_, reward_fn)

    with mp.Pool(cfg.num_env_workers) as pool:
        pool.map(_entry, [(i, cfg) for i in range(cfg.num_env_workers)])


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="nano-slime Environment Worker")
    parser.add_argument("--redis_url", default="redis://localhost:6379")
    parser.add_argument("--docker_image", default="nano-slime-sandbox:latest")
    parser.add_argument("--docker_timeout", type=int, default=120)
    parser.add_argument("--num_env_workers", type=int, default=16)
    parser.add_argument(
        "--reward_module",
        help="Python module:function path for custom reward (e.g. 'my_rewards:score')",
    )
    args = parser.parse_args()

    cfg = NanoSlimeConfig(
        redis_url=args.redis_url,
        docker_image=args.docker_image,
        docker_timeout=args.docker_timeout,
        num_env_workers=args.num_env_workers,
    )

    reward_fn = None
    if args.reward_module:
        mod_path, fn_name = args.reward_module.rsplit(":", 1)
        mod = importlib.import_module(mod_path)
        reward_fn = getattr(mod, fn_name)

    run_workers(cfg, reward_fn)


if __name__ == "__main__":
    main()
