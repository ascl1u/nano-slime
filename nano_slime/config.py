from dataclasses import dataclass, field


@dataclass
class NanoSlimeConfig:
    # --- Model ---
    model_name_or_path: str = "Qwen/Qwen2.5-0.5B"
    is_moe: bool = False

    # --- GRPO ---
    G: int = 8
    eps_low: float = 0.2
    eps_high: float = 0.28
    icepop_beta: float = 5.0
    reward_epsilon: float = 1e-8

    # --- Async ---
    max_trajectory_age: int = 2
    sync_interval: int = 1

    # --- Training ---
    learning_rate: float = 1e-6
    max_grad_norm: float = 1.0
    max_new_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0

    # --- Infrastructure ---
    redis_url: str = "redis://localhost:6379"
    weight_checkpoint_path: str = "./checkpoints"
    docker_image: str = "nano-slime-sandbox:latest"
    docker_timeout: int = 120
    num_env_workers: int = 16

    # --- Redis stream names ---
    pending_eval_stream: str = "pending_eval"
    verified_stream: str = "verified_trajectories"
    completed_groups_stream: str = "completed_groups"
    consumer_group: str = "nano_slime"
