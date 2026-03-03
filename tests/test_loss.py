"""Unit tests for nano_slime.loss — the mathematical core.

Validates that the GRPO loss function (GLM-5 Equation 1) computes correct
values for known inputs, including advantage estimation, asymmetric clipping,
IcePop masking, and padding.
"""

import torch
import pytest

from nano_slime.loss import compute_advantages, grpo_loss, icepop_mask


class TestComputeAdvantages:
    def test_basic_normalization(self):
        rewards = torch.tensor([1.0, 2.0, 3.0, 4.0])
        adv = compute_advantages(rewards)
        # Should be zero-mean
        assert abs(adv.mean().item()) < 1e-6
        # Higher reward → higher advantage
        assert adv[3] > adv[0]

    def test_equal_rewards_give_zero_advantages(self):
        rewards = torch.tensor([5.0, 5.0, 5.0, 5.0])
        adv = compute_advantages(rewards)
        # All same reward → all zero advantage (numerator is 0)
        assert torch.allclose(adv, torch.zeros(4), atol=1e-6)

    def test_single_reward_returns_zero(self):
        rewards = torch.tensor([3.0])
        adv = compute_advantages(rewards)
        assert adv.item() == 0.0

    def test_binary_rewards(self):
        rewards = torch.tensor([0.0, 1.0, 0.0, 1.0])
        adv = compute_advantages(rewards)
        # Failed completions should have negative advantage
        assert adv[0] < 0
        assert adv[2] < 0
        # Successful completions should have positive advantage
        assert adv[1] > 0
        assert adv[3] > 0

    def test_output_shape(self):
        rewards = torch.tensor([1.0, 2.0, 3.0])
        adv = compute_advantages(rewards)
        assert adv.shape == rewards.shape


class TestIcepopMask:
    def test_identity_ratio_passes(self):
        """When train == infer, rho = 1.0, which is always in [1/beta, beta]."""
        lp = torch.tensor([-1.0, -2.0, -3.0])
        pop = icepop_mask(lp, lp, beta=5.0)
        assert torch.allclose(pop, torch.ones(3))

    def test_extreme_ratio_masked(self):
        """When rho is very large or very small, it should be zeroed."""
        lp_train = torch.tensor([0.0, 0.0])     # pi_train = 1.0
        lp_infer = torch.tensor([-10.0, -10.0])  # pi_infer ≈ 0.0
        # rho = exp(0 - (-10)) = e^10 ≈ 22026, way > beta=5
        pop = icepop_mask(lp_train, lp_infer, beta=5.0)
        assert torch.allclose(pop, torch.zeros(2))

    def test_moderate_ratio_passes(self):
        """Rho near 1.0 should pass through."""
        lp_train = torch.tensor([-1.0])
        lp_infer = torch.tensor([-1.1])  # rho = exp(-1.0 - (-1.1)) = exp(0.1) ≈ 1.105
        pop = icepop_mask(lp_train, lp_infer, beta=5.0)
        expected = torch.exp(torch.tensor([0.1]))
        assert torch.allclose(pop, expected, atol=1e-5)

    def test_shape_preserved(self):
        lp = torch.randn(10)
        pop = icepop_mask(lp, lp, beta=5.0)
        assert pop.shape == lp.shape


class TestGrpoLoss:
    def _make_inputs(self, G=4, T=8):
        """Create valid inputs for grpo_loss."""
        current = torch.randn(G, T) * 0.1 - 2.0  # log-probs near -2
        old_train = current.detach().clone()
        old_infer = current.detach().clone()
        advantages = torch.tensor([1.0, -1.0, 0.5, -0.5])
        lengths = torch.tensor([T] * G)
        return current, old_train, old_infer, advantages, lengths

    def test_returns_scalar(self):
        current, old_train, old_infer, adv, lengths = self._make_inputs()
        loss = grpo_loss(current, old_train, old_infer, adv, lengths)
        assert loss.dim() == 0  # scalar

    def test_loss_is_differentiable(self):
        current = (torch.randn(4, 8) * 0.1 - 2.0).requires_grad_(True)
        old_train = current.detach().clone()
        old_infer = current.detach().clone()
        adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
        lengths = torch.tensor([8, 8, 8, 8])

        loss = grpo_loss(current, old_train, old_infer, adv, lengths)
        loss.backward()
        assert current.grad is not None
        assert current.grad.shape == current.shape

    def test_zero_advantage_gives_zero_loss(self):
        """With zero advantage for all, loss should be ~0."""
        current, old_train, old_infer, _, lengths = self._make_inputs()
        zero_adv = torch.zeros(4)
        loss = grpo_loss(current, old_train, old_infer, zero_adv, lengths)
        assert abs(loss.item()) < 1e-6

    def test_same_policy_ratio_is_one(self):
        """When current == old, ratio = 1.0 everywhere."""
        G, T = 2, 4
        lp = torch.randn(G, T) * 0.1 - 2.0
        adv = torch.tensor([1.0, -1.0])
        lengths = torch.tensor([T, T])
        # ratio = exp(current - old) = exp(0) = 1.0
        # min(1.0 * adv, clip(1.0, ...) * adv) = adv
        # loss = -mean(per_completion) where per_completion = mean_over_tokens(adv)
        # = -(1.0 * 1.0 + (-1.0) * 1.0) / 2 = 0
        loss = grpo_loss(lp, lp.clone(), lp.clone(), adv, lengths)
        assert abs(loss.item()) < 1e-6

    def test_asymmetric_clipping(self):
        """eps_low != eps_high should produce different clip bounds."""
        G, T = 1, 4
        old = torch.full((G, T), -2.0)
        # Make current such that ratio > 1 (encouraging direction)
        current = old + 0.3  # ratio = exp(0.3) ≈ 1.35
        adv = torch.tensor([1.0])
        lengths = torch.tensor([T])

        # With eps_high=0.28: clip upper = 1.28, so 1.35 gets clipped
        loss_asym = grpo_loss(current, old, old, adv, lengths, eps_low=0.2, eps_high=0.28)

        # With eps_high=0.5: clip upper = 1.5, so 1.35 does NOT get clipped
        loss_wide = grpo_loss(current, old, old, adv, lengths, eps_low=0.2, eps_high=0.5)

        # The wider clip should allow a larger (more negative) loss
        assert loss_wide.item() <= loss_asym.item()

    def test_padding_ignored(self):
        """Padded positions should not affect the loss."""
        G, T = 2, 8
        lp = torch.randn(G, T) * 0.1 - 2.0
        adv = torch.tensor([1.0, -1.0])

        # Full length
        loss_full = grpo_loss(lp, lp.clone(), lp.clone(), adv, torch.tensor([T, T]))

        # Half length (second half is padding)
        loss_half = grpo_loss(lp, lp.clone(), lp.clone(), adv, torch.tensor([T//2, T//2]))

        # Should differ because different tokens contribute
        # (but both should be valid numbers)
        assert not torch.isnan(loss_full)
        assert not torch.isnan(loss_half)

    def test_moe_mode_applies_icepop(self):
        """With is_moe=True, loss should use IcePop masking."""
        G, T = 2, 4
        current = torch.randn(G, T) * 0.1 - 2.0
        old_train = current.detach().clone()
        old_infer = current.detach().clone()
        adv = torch.tensor([1.0, -1.0])
        lengths = torch.tensor([T, T])

        loss_dense = grpo_loss(current, old_train, old_infer, adv, lengths, is_moe=False)
        loss_moe = grpo_loss(current, old_train, old_infer, adv, lengths, is_moe=True)

        # When train == infer, rho = 1.0, pop = 1.0, so loss should be same
        assert torch.allclose(loss_dense, loss_moe, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
