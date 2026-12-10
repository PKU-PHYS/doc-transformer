import unittest
import torch

from config import get_configs
from model.value_encoder import CountSketchStringEncoder, ValueEncoder


class TestCountSketchStringEncoder(unittest.TestCase):
    def test_zero_init_exact_equivalence_and_gradient_flow(self):
        torch.manual_seed(0)
        enc_off = ValueEncoder(d_model=64, frozen_lm_dim=32, n_fourier_feats=16, fourier_learnable=True)
        torch.manual_seed(0)
        enc_on = ValueEncoder(
            d_model=64,
            frozen_lm_dim=32,
            n_fourier_feats=16,
            fourier_learnable=True,
            use_countsketch_text=True,
            countsketch_buckets=1024,
            countsketch_dim=32,
        )
        # Copy shared weights to verify exact step-0 zero-init identity
        enc_on.load_state_dict(enc_off.state_dict(), strict=False)

        types = ["string", "string", "number", "string"]
        raws = ["Ti", "O", 2.33, "Pm-3m"]
        lm_emb = torch.randn(3, 32)
        out_off = enc_off(types, raws, lm_embeddings=lm_emb)
        out_on = enc_on(types, raws, lm_embeddings=lm_emb)
        self.assertLess((out_off - out_on).abs().max().item(), 1e-6)

        # Verify gradients flow cleanly into CountSketch out_proj even at step 0, and into tables after 1 step
        loss = out_on.pow(2).sum()
        loss.backward()
        self.assertIsNotNone(enc_on.countsketch_encoder.out_proj.weight.grad)
        self.assertGreater(enc_on.countsketch_encoder.out_proj.weight.grad.abs().sum().item(), 0.0)

        with torch.no_grad():
            enc_on.countsketch_encoder.out_proj.weight.normal_(std=0.1)
        enc_on.zero_grad()
        out_on2 = enc_on(types, raws, lm_embeddings=lm_emb)
        out_on2.pow(2).sum().backward()
        self.assertGreater(enc_on.countsketch_encoder.table0.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(enc_on.countsketch_encoder.table1.weight.grad.abs().sum().item(), 0.0)

    def test_deterministic_hashing_and_symbol_separation(self):
        cs1 = CountSketchStringEncoder(d_model=64, num_buckets=1024, id_dim=32)
        cs2 = CountSketchStringEncoder(d_model=64, num_buckets=1024, id_dim=32)
        symbols = ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ti", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "As", "Se", "Zr", "Ba", "La", "Pb"]
        hashes1 = [cs1._hash_string(s) for s in symbols]
        hashes2 = [cs2._hash_string(s) for s in symbols]
        self.assertEqual(hashes1, hashes2)
        # All 29 distinct short chemical symbols must have unique (idx0, idx1, s0, s1) signatures
        self.assertEqual(len(set(hashes1)), len(symbols))


if __name__ == "__main__":
    unittest.main()
