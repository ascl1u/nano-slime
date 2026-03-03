"""GLM-5 Equation 1: Zero-KL, IcePop-masked, asymmetrically-clipped GRPO loss.

This is the mathematical core of nano-slime.  Every function is a pure tensor
operation with no side effects, making it easy to unit-test in isolation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Outcome-level, group-relative advantage estimation.

    Args:
        rewards: shape (G,) — scalar rewards for each completion in a group.
        eps: numerical stability for std normalization.

    Returns:
        advantages: shape (G,) — A_hat_i = (r_i - mean) / (std + eps).
    """
    if rewards.numel() <= 1:
        return torch.zeros_like(rewards)
    mean = rewards.mean()
    std = rewards.std(correction=1)
    return (rewards - mean) / (std + eps)


def icepop_mask(
    log_probs_train: torch.Tensor,
    log_probs_infer: torch.Tensor,
    beta: float = 5.0,
) -> torch.Tensor:
    """IcePop token-level masking for MoE train/infer mismatch.

    Args:
        log_probs_train: (T,) log pi_train(y_t | ...) under training forward pass.
        log_probs_infer: (T,) log pi_infer(y_t | ...) under inference forward pass.
        beta: masking bound — tokens with rho outside [1/beta, beta] are zeroed.

    Returns:
        pop_values: (T,) — rho where rho in [1/beta, beta], else 0.
    """
    rho = (log_probs_train - log_probs_infer).exp()
    lo, hi = 1.0 / beta, beta
    mask = (rho >= lo) & (rho <= hi)
    return rho * mask.float()


def grpo_loss(
    current_log_probs: torch.Tensor,
    old_log_probs_train: torch.Tensor,
    old_log_probs_infer: torch.Tensor,
    advantages: torch.Tensor,
    completion_lengths: torch.Tensor,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    icepop_beta: float = 5.0,
    is_moe: bool = False,
) -> torch.Tensor:
    """GLM-5 Equation 1 — the full async GRPO loss.

    Args:
        current_log_probs:   (G, T) log pi_theta(y_t | x, y_<t)    [current policy]
        old_log_probs_train: (G, T) log pi^train_{theta_old}(y_t)   [old policy, train mode]
        old_log_probs_infer: (G, T) log pi^infer_{theta_old}(y_t)   [old policy, infer mode]
        advantages:          (G,)   outcome-level advantages A_hat_i
        completion_lengths:  (G,)   number of valid tokens per completion (for masking padding)
        eps_low:  lower clip bound
        eps_high: upper clip bound
        icepop_beta: IcePop masking bound (only used when is_moe=True)
        is_moe: whether to apply IcePop masking

    Returns:
        Scalar loss (to be .backward()'d).
    """
    G, T = current_log_probs.shape

    # Policy ratio: r_{i,t} = pi_theta / pi^train_{theta_old}
    log_ratio = current_log_probs - old_log_probs_train
    ratio = log_ratio.exp()  # (G, T)

    # Expand advantages to token level: same A_hat_i for every token in y_i
    adv = advantages.unsqueeze(1).expand_as(ratio)  # (G, T)

    # Asymmetric clipping
    clipped_ratio = ratio.clamp(1.0 - eps_low, 1.0 + eps_high)
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    per_token_loss = torch.min(surr1, surr2)  # (G, T)

    # IcePop masking (MoE only; no-op for dense)
    if is_moe:
        pop = icepop_mask(old_log_probs_train, old_log_probs_infer, icepop_beta)
        per_token_loss = per_token_loss * pop
    # For dense models, pop() = 1.0 everywhere → skip multiplication entirely.

    # Mask out padding tokens
    padding_mask = torch.arange(T, device=current_log_probs.device).unsqueeze(0) < completion_lengths.unsqueeze(1)
    per_token_loss = per_token_loss * padding_mask.float()  # (G, T)

    # Length-normalized mean over tokens, then mean over group
    per_completion = per_token_loss.sum(dim=1) / completion_lengths.float().clamp(min=1)  # (G,)
    loss = -per_completion.mean()  # scalar, negated for gradient ascent → descent

    return loss
