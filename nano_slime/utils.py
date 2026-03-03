from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import redis
import torch

from nano_slime.config import NanoSlimeConfig

log = logging.getLogger("nano_slime")


# ---------------------------------------------------------------------------
# Trajectory schema (Section 7 of DESIGN.md)
# ---------------------------------------------------------------------------

class FailureReason(str, Enum):
    SUCCESS = "SUCCESS"
    MODEL_FAILURE = "MODEL_FAILURE"
    ENV_CRASH = "ENV_CRASH"


@dataclass
class Trajectory:
    prompt_hash: str = ""
    prompt: str = ""
    completion: str = ""
    token_log_probs: list[float] = field(default_factory=list)
    token_log_probs_train: list[float] = field(default_factory=list)
    weight_version: int = 0

    reward: float = 0.0
    failure_reason: str = FailureReason.SUCCESS.value

    advantage: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> Trajectory:
        return cls(**json.loads(raw))


# ---------------------------------------------------------------------------
# Prompt hashing
# ---------------------------------------------------------------------------

def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Redis helpers — thin wrappers around Redis Streams
# ---------------------------------------------------------------------------

def get_redis(cfg: NanoSlimeConfig) -> redis.Redis:
    return redis.Redis.from_url(cfg.redis_url, decode_responses=True)


def ensure_consumer_group(r: redis.Redis, stream: str, group: str) -> None:
    """Create stream + consumer group if they don't exist."""
    try:
        r.xgroup_create(stream, group, id="0", mkstream=True)
    except redis.exceptions.ResponseError as e:
        if "BUSYGROUP" not in str(e):
            raise


def stream_push(r: redis.Redis, stream: str, traj: Trajectory) -> str:
    """Push a trajectory into a Redis stream. Returns the message ID."""
    return r.xadd(stream, {"data": traj.to_json()})


def stream_push_batch(r: redis.Redis, stream: str, trajs: list[Trajectory]) -> None:
    pipe = r.pipeline()
    for t in trajs:
        pipe.xadd(stream, {"data": t.to_json()})
    pipe.execute()


def stream_pull(
    r: redis.Redis,
    stream: str,
    group: str,
    consumer: str,
    count: int = 1,
    block_ms: int = 2000,
) -> list[tuple[str, Trajectory]]:
    """Pull up to *count* trajectories from a consumer group.

    Returns list of (message_id, Trajectory).
    """
    resp = r.xreadgroup(group, consumer, {stream: ">"}, count=count, block=block_ms)
    results = []
    for _stream_name, messages in resp:
        for msg_id, fields in messages:
            traj = Trajectory.from_json(fields["data"])
            results.append((msg_id, traj))
    return results


def stream_ack(r: redis.Redis, stream: str, group: str, *msg_ids: str) -> None:
    if msg_ids:
        r.xack(stream, group, *msg_ids)


# ---------------------------------------------------------------------------
# Weight I/O — checkpoint save/load with version tracking
# ---------------------------------------------------------------------------

def _ckpt_dir(cfg: NanoSlimeConfig) -> Path:
    return Path(cfg.weight_checkpoint_path)


def _version_file(cfg: NanoSlimeConfig) -> Path:
    return _ckpt_dir(cfg) / "latest_version.txt"


def _weights_file(cfg: NanoSlimeConfig, version: int) -> Path:
    return _ckpt_dir(cfg) / f"weights_v{version}.pt"


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    version: int,
    cfg: NanoSlimeConfig,
) -> None:
    ckpt_dir = _ckpt_dir(cfg)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "version": version},
        _weights_file(cfg, version),
    )
    _version_file(cfg).write_text(str(version))

    old = version - 3
    old_path = _weights_file(cfg, old)
    if old_path.exists():
        old_path.unlink()

    log.info("Saved checkpoint v%d", version)


def get_latest_version(cfg: NanoSlimeConfig) -> int:
    vf = _version_file(cfg)
    if vf.exists():
        return int(vf.read_text().strip())
    return -1


def load_checkpoint(
    model: torch.nn.Module,
    cfg: NanoSlimeConfig,
    version: Optional[int] = None,
    device: str = "cpu",
) -> int:
    """Load weights into *model*. Returns the loaded version (-1 if none)."""
    if version is None:
        version = get_latest_version(cfg)
    if version < 0:
        return -1
    path = _weights_file(cfg, version)
    if not path.exists():
        return -1
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    log.info("Loaded checkpoint v%d", version)
    return version
