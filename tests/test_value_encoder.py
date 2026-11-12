import unittest

import torch

from config import ModelConfig
from model.transformer import GlobalTransformer
from model.value_encoder import ValueEncoder


class ValueEncoderContinuityAndFilmTests(unittest.TestCase):
    def test_default_config_enables_same_path_template_and_unit_compression(self):
        cfg = ModelConfig(d_model=16, n_layers=1, n_heads=4, d_ff=32)
        self.assertTrue(cfg.bias_same_path_template)
        self.assertEqual(cfg.loss_compression_scale, 1.0)
        gt = GlobalTransformer(cfg)
        self.assertIn("same_path_template", gt.bias_encoder._encoders)
        self.assertTrue(gt.bias_encoder._enabled["same_path_template"])

    def test_smooth_two_octave_continuity_across_powers_of_two_and_zero(self):
        torch.manual_seed(42)
        encoder = ValueEncoder(
            d_model=32,
            frozen_lm_dim=8,
            n_fourier_feats=16,
            fourier_learnable=False,
        )
        # Octave boundaries ±2^k: smooth C^1 transition (no frexp cliff!)
        delta = 1e-5
        for b in [-4.0, -2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0, 4.0]:
            vals = [b - delta, b, b + delta]
            embs = encoder(["number", "number", "number"], vals)
            jump_left = (embs[1] - embs[0]).abs().max().item()
            jump_right = (embs[2] - embs[1]).abs().max().item()
            self.assertLess(jump_left, 5e-3, f"Discontinuity left of {b}: {jump_left}")
            self.assertLess(jump_right, 5e-3, f"Discontinuity right of {b}: {jump_right}")

        # Zero crossing below eps = 2^exponent_min (= 2^-50 ≈ 8.88e-16): smooth sign transition!
        zero_delta = 1e-21
        z_embs = encoder(["number", "number", "number"], [-zero_delta, 0.0, zero_delta])
        self.assertLess((z_embs[1] - z_embs[0]).abs().max().item(), 1e-4)
        self.assertLess((z_embs[2] - z_embs[1]).abs().max().item(), 1e-4)

    def test_zero_initialized_path_film_preserves_numeric_encoding(self):
        torch.manual_seed(123)
        base = ValueEncoder(
            d_model=8,
            frozen_lm_dim=4,
            n_fourier_feats=4,
            fourier_learnable=False,
        )
        torch.manual_seed(123)
        film = ValueEncoder(
            d_model=8,
            frozen_lm_dim=4,
            n_fourier_feats=4,
            fourier_learnable=False,
            numeric_path_film=True,
        )
        film.mantissa_encoder.load_state_dict(base.mantissa_encoder.state_dict())
        film.exponent_embed.load_state_dict(base.exponent_embed.state_dict())

        node_types = ["number", "number"]
        raw_values = [0.5, 12.0]
        path_context = torch.randn(2, 8)

        base_out = base(node_types, raw_values)
        film_out = film(node_types, raw_values, path_context=path_context)

        self.assertTrue(torch.allclose(base_out, film_out, atol=1e-6))

    def test_path_film_requires_path_context_for_numbers(self):
        encoder = ValueEncoder(
            d_model=8,
            frozen_lm_dim=4,
            n_fourier_feats=4,
            fourier_learnable=False,
            numeric_path_film=True,
        )
        with self.assertRaisesRegex(ValueError, "path_context"):
            encoder(["number"], [1.0])


if __name__ == "__main__":
    unittest.main()
