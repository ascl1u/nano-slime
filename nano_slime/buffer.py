"""Async Replay Buffer — staleness/crash filtering + group aggregation (DESIGN.md Section 2C).

Sits between the Environment Workers and the Trainer. Ingests verified
trajectories, filters stale / crashed ones, groups by prompt_hash, and
dispatches Completed Groups once G valid completions accumulate.

Can run as a standalone process or be embedded in the Trainer loop.

Usage:
    python -m nano_slime.buffer [--redis_url ...]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict
from typing import Optional

from nano_slime.config import NanoSlimeConfig
from nano_slime.utils import (
    FailureReason,
    Trajectory,
    ensure_consumer_group,
    get_latest_version,
    get_redis,
    stream_ack,
    stream_pull,
)

log = logging.getLogger("nano_slime.buffer")


class ReplayBuffer:
    """In-process replay buffer backed by Redis streams."""

    def __init__(self, cfg: NanoSlimeConfig):
        self.cfg = cfg
        self.r = get_redis(cfg)
        self._groups: dict[str, list[Trajectory]] = defaultdict(list)
        self._consumer = "buffer-0"

        ensure_consumer_group(self.r, cfg.verified_stream, cfg.consumer_group)
        ensure_consumer_group(self.r, cfg.completed_groups_stream, cfg.consumer_group)

    def current_weight_version(self) -> int:
        v = get_latest_version(self.cfg)
        return max(v, 0)

    def _is_stale(self, traj: Trajectory) -> bool:
        current = self.current_weight_version()
        return (current - traj.weight_version) > self.cfg.max_trajectory_age

    @staticmethod
    def _is_crashed(traj: Trajectory) -> bool:
        return traj.failure_reason == FailureReason.ENV_CRASH.value

    def _try_form_group(self, prompt_hash: str) -> Optional[list[Trajectory]]:
        """Attempt to form a Completed Group of G valid trajectories.

        Applies GLM-5 incomplete-group handling:
          - If >= G valid: take first G.
          - If >= G/2 valid: pad by repeating valid samples.
          - If < G/2 valid:  drop the group entirely.
        """
        pool = self._groups[prompt_hash]

        current_wv = self.current_weight_version()
        valid = [
            t for t in pool
            if not self._is_crashed(t) and (current_wv - t.weight_version) <= self.cfg.max_trajectory_age
        ]

        G = self.cfg.G

        if len(valid) >= G:
            group = valid[:G]
            del self._groups[prompt_hash]
            return group

        if len(pool) < G:
            return None

        if len(valid) >= G // 2:
            group = list(valid)
            while len(group) < G:
                group.append(random.choice(valid))
            del self._groups[prompt_hash]
            log.info(
                "Padded group %s: %d valid → %d (G=%d)",
                prompt_hash, len(valid), len(group), G,
            )
            return group

        log.info("Dropped group %s: only %d/%d valid", prompt_hash, len(valid), G)
        del self._groups[prompt_hash]
        return None

    def ingest_batch(self, block_ms: int = 2000) -> list[list[Trajectory]]:
        """Pull from Redis, filter, group, and return any Completed Groups."""
        messages = stream_pull(
            self.r, self.cfg.verified_stream, self.cfg.consumer_group,
            self._consumer, count=64, block_ms=block_ms,
        )

        completed: list[list[Trajectory]] = []
        ack_ids: list[str] = []

        for msg_id, traj in messages:
            ack_ids.append(msg_id)

            if self._is_stale(traj):
                log.debug("Discarded stale trajectory (wv=%d)", traj.weight_version)
                continue
            if self._is_crashed(traj):
                log.debug("Discarded crashed trajectory")
                continue

            self._groups[traj.prompt_hash].append(traj)

            group = self._try_form_group(traj.prompt_hash)
            if group is not None:
                completed.append(group)

        if ack_ids:
            stream_ack(self.r, self.cfg.verified_stream, self.cfg.consumer_group, *ack_ids)

        return completed

    def dispatch_groups(self, groups: list[list[Trajectory]]) -> None:
        """Push Completed Groups to the Trainer's stream."""
        for group in groups:
            payload = json.dumps([t.to_json() for t in group])
            self.r.xadd(self.cfg.completed_groups_stream, {"data": payload})
        if groups:
            log.info("Dispatched %d completed group(s)", len(groups))


def run_buffer(cfg: NanoSlimeConfig) -> None:
    buf = ReplayBuffer(cfg)
    log.info("Replay buffer started (G=%d, max_age=%d)", cfg.G, cfg.max_trajectory_age)

    while True:
        groups = buf.ingest_batch(block_ms=2000)
        if groups:
            buf.dispatch_groups(groups)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="nano-slime Replay Buffer")
    parser.add_argument("--redis_url", default="redis://localhost:6379")
    parser.add_argument("--G", type=int, default=8)
    parser.add_argument("--max_trajectory_age", type=int, default=2)
    args = parser.parse_args()

    cfg = NanoSlimeConfig(
        redis_url=args.redis_url,
        G=args.G,
        max_trajectory_age=args.max_trajectory_age,
    )
    run_buffer(cfg)


if __name__ == "__main__":
    main()
