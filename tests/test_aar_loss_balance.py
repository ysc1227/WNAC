"""CPU-only regression tests; no datasets, checkpoints, or optimizer updates."""

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import argbind
import torch
import yaml

from scripts.training import aar


BLOCK_LENGTHS = [4, 12, 20, 32, 46, 62, 80, 100, 124, 148, 174]
SCHEDULE = [1.0, 0.75, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
CONFIG = Path("conf/aar/wnac_1_blockwise_pivot005_balanced_ce_taper4.yml")


class ToyGenerator(torch.nn.Module):
    prediction_mode = "stage"

    def __init__(self):
        super().__init__()
        self.stage_lengths = [4] + [n // 2 for n in BLOCK_LENGTHS[1:] for _ in range(2)]
        self.blocks_by_stage = [[0]] + [[2 * i - 1, 2 * i] for i in range(1, 11)]
        self.ce = torch.nn.Parameter(torch.linspace(0.2, 4.0, 2 * sum(BLOCK_LENGTHS), dtype=torch.float64).view(2, -1))
        self.cond_drop_rate = 0.25

    def _ar_position_blocks(self):
        return self.blocks_by_stage

    def _compose_chunk_condition(self, **kwargs):
        return kwargs["label_B"]

    def forward(self, condition, inputs):
        # Treat logits[..., 0] as independently adjustable token losses.  This
        # isolates aggregation gradients from a particular softmax model.
        return self.ce.unsqueeze(-1)

    def codes(self):
        return [torch.zeros(2, n, dtype=torch.long) for n in self.stage_lengths]


def fake_inputs(generator, vae, codes):
    labels = torch.cat(codes, dim=1)
    return torch.zeros(2, labels.shape[1], 1), labels, codes


def fake_ce(logits, codes):
    return logits[..., 0]


def expected_weights(generator, schedule, strength=1.0):
    coefficients = []
    total = sum(BLOCK_LENGTHS)
    for n, value in zip(BLOCK_LENGTHS, schedule):
        block_mass = n / total + strength * value * (1 / len(BLOCK_LENGTHS) - n / total)
        coefficients.extend([block_mass / n] * n)
    return generator.ce.new_tensor(coefficients)


def legacy_reference(ce, codes, generator, mode, strength):
    token = ce.mean()
    if mode == "token":
        return token
    stages = list(torch.split(ce, generator.stage_lengths, dim=1))
    if mode == "stage":
        balanced = torch.stack([x.mean() for x in stages]).mean()
    else:
        blocks = [torch.cat([stages[p] for p in block], dim=1) for block in generator._ar_position_blocks()]
        means = torch.stack([x.mean() for x in blocks])
        if mode == "block":
            balanced = means.mean()
        else:
            anchor = BLOCK_LENGTHS[0] / sum(BLOCK_LENGTHS)
            balanced = anchor * means[0] + (1 - anchor) * means[1:].mean()
    return (1 - strength) * token + strength * balanced


class ScheduledLossTests(unittest.TestCase):
    def setUp(self):
        self.model = ToyGenerator()
        self.codes = self.model.codes()

    def loss(self, schedule=SCHEDULE, strength=1.0, mode="block-scheduled"):
        return aar.balanced_ce_loss(self.model.ce, self.codes, self.model, mode, strength, schedule)

    def test_taper_matches_formula_and_gradient(self):
        weights = expected_weights(self.model, SCHEDULE)
        expected = (self.model.ce * weights).sum(dim=1).mean()
        actual = self.loss()
        torch.testing.assert_close(actual, expected)
        gradient, = torch.autograd.grad(actual, self.model.ce)
        torch.testing.assert_close(gradient, weights.expand_as(gradient) / 2)

    def test_tail_gradient_is_exactly_token_ce(self):
        gradient, = torch.autograd.grad(self.loss(), self.model.ce)
        base = torch.full_like(gradient, 1 / self.model.ce.numel())
        start = sum(BLOCK_LENGTHS[:4])
        self.assertTrue(torch.equal(gradient[:, start:], base[:, start:]))
        self.assertTrue(torch.all(gradient[:, :start] > base[:, :start]))

    def test_zero_schedule_is_exactly_token_ce(self):
        self.assertTrue(torch.equal(self.loss([0.0] * 11), self.model.ce.mean()))

    def test_all_ones_matches_original_block_balance(self):
        for strength in (0.0, 0.1, 1.0):
            with self.subTest(strength=strength):
                actual = self.loss([1.0] * 11, strength)
                expected = aar.balanced_ce_loss(self.model.ce, self.codes, self.model, "block", strength)
                torch.testing.assert_close(actual, expected)
                ga, = torch.autograd.grad(actual, self.model.ce)
                ge, = torch.autograd.grad(expected, self.model.ce)
                torch.testing.assert_close(ga, ge)

    def test_global_strength_scales_schedule(self):
        torch.testing.assert_close(self.loss(strength=0.1), self.loss([x * 0.1 for x in SCHEDULE]))

    def test_no_weight_renormalization(self):
        ce = torch.ones_like(self.model.ce)
        result = aar.balanced_ce_loss(ce, self.codes, self.model, "block-scheduled", 1.0, SCHEDULE)
        self.assertGreater(result.item(), 1.0)
        torch.testing.assert_close(result, expected_weights(self.model, SCHEDULE).sum())

    def test_legacy_losses_and_gradients_unchanged(self):
        for mode in ("token", "stage", "block", "anchor-pair"):
            for strength in (0.0, 0.1, 1.0):
                with self.subTest(mode=mode, strength=strength):
                    actual = aar.balanced_ce_loss(self.model.ce, self.codes, self.model, mode, strength)
                    expected = legacy_reference(self.model.ce, self.codes, self.model, mode, strength)
                    torch.testing.assert_close(actual, expected)
                    ga, = torch.autograd.grad(actual, self.model.ce)
                    ge, = torch.autograd.grad(expected, self.model.ce)
                    torch.testing.assert_close(ga, ge)

    def test_bad_schedules_fail(self):
        cases = (None, "1,0,0", [0.0] * 8, [0.0] * 12,
                 [float("nan")] * 11, [float("inf")] * 11, [-0.1] * 11,
                 [1.1] * 11, ["bad"] * 11)
        for values in cases:
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.loss(values)

    def test_bad_global_strength_fails(self):
        for strength in (-0.1, 1.1, float("nan")):
            with self.subTest(strength=strength), self.assertRaises(ValueError):
                self.loss(strength=strength)

    def test_schedule_with_wrong_mode_fails(self):
        for mode in ("token", "stage", "block", "anchor-pair"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.loss(mode=mode)

    def test_next_token_mode_rejected(self):
        self.model.prediction_mode = "token"
        with self.assertRaisesRegex(ValueError, "next-token"):
            self.loss()

    def test_blocks_must_partition_stages(self):
        self.model.blocks_by_stage[-1] = self.model.blocks_by_stage[-2]
        with self.assertRaisesRegex(ValueError, "partition"):
            self.loss()

    def test_forward_and_streaming_backward_use_same_schedule(self):
        conditions = torch.zeros(2, 512, dtype=torch.float64)
        chunks = [(0, 2, self.codes), (1, 2, self.codes)]
        accel = SimpleNamespace(backward=lambda loss: loss.backward())
        with patch.object(aar, "iter_aar_code_chunks", side_effect=lambda *args: iter(chunks)), \
             patch.object(aar, "build_aar_batch_inputs", side_effect=fake_inputs):
            _, _, _, val_loss = aar.forward_aar_code_chunks(
                self.model, None, conditions, self.codes, fake_ce, "block-scheduled", 1.0, SCHEDULE)
            loss, token, _, tokens, _, count = aar.backward_aar_code_chunks_streaming(
                self.model, None, conditions, self.codes, fake_ce, accel, "block-scheduled", 1.0, SCHEDULE)
        torch.testing.assert_close(loss, val_loss)
        torch.testing.assert_close(token, self.model.ce.mean())
        torch.testing.assert_close(self.model.ce.grad, expected_weights(self.model, SCHEDULE).expand_as(self.model.ce) / 2)
        self.assertEqual(tokens, 2 * self.model.ce.numel())
        self.assertEqual(count, 2)

    def test_yaml_and_real_argbind_parser(self):
        config = yaml.safe_load(CONFIG.read_text())
        self.assertEqual(config["loss_balance_lambdas"], SCHEDULE)
        self.assertEqual(config["loss_balance"], "block-scheduled")
        self.assertEqual(config["loss_balance_lambda"], 1.0)
        self.assertIn("wavescale_21_1024_pivot005", config["vae_path"])
        self.assertNotIn("shape_matched", config["vae_path"])
        baseline = yaml.safe_load(Path("conf/aar/wnac_1_blockwise_pivot005_balanced_ce_010.yml").read_text())
        for key, value in baseline.items():
            if key not in ("loss_balance", "loss_balance_lambda", "save_path"):
                self.assertEqual(config[key], value, key)
        with patch.object(sys, "argv", ["aar", "--args.load", str(CONFIG)]):
            args = argbind.parse_args()
        self.assertEqual(args["loss_balance_lambdas"], SCHEDULE)
        self.assertEqual(args["save_path"], config["save_path"])
        self.assertEqual(aar._validate_block_lambdas(self.model, args["loss_balance_lambdas"]), SCHEDULE)

    def test_cli_schedule_and_loss_mode_are_not_silently_ignored(self):
        argv = ["aar", "--args.load", str(CONFIG), "--loss_balance", "block-scheduled",
                "--loss_balance_lambda", "0.5", "--loss_balance_lambdas", "0 0 0 0 0 0 0 0 0 0 0"]
        with patch.object(sys, "argv", argv):
            args = argbind.parse_args()
        self.assertEqual(args["args.unknown"], [])
        self.assertEqual(args["loss_balance"], "block-scheduled")
        self.assertEqual(args["loss_balance_lambda"], 0.5)
        self.assertEqual(args["loss_balance_lambdas"], [0.0] * 11)

    def test_train_routes_schedule_to_training_and_validation_not_sampling(self):
        tree = ast.parse(Path(aar.__file__).read_text())
        train = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "train")
        calls = {node.func.id: node for node in ast.walk(train)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                 and node.func.id in ("train_loop", "validate", "save_samples")}
        for name in ("train_loop", "validate"):
            self.assertIn("loss_balance_lambdas", {kw.arg for kw in calls[name].keywords})
        self.assertNotIn("loss_balance_lambdas", {kw.arg for kw in calls["save_samples"].keywords})


if __name__ == "__main__":
    unittest.main()
