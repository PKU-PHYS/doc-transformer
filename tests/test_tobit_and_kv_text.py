"""Unit tests for Universal Leaky-Tobit-L1 loss and key-prefixed string encoding."""

import unittest
import torch

from config import get_configs
from model.document_transformer import DocumentTransformer
from model.json_parser import JSONParser
from data.base import collate_fn


class _RecordingLM:
    def __init__(self, d=384):
        self._d = d
        self.seen_texts = []

    def dim(self):
        return self._d

    def encode(self, texts):
        self.seen_texts.extend(texts)
        out = []
        for t in texts:
            h = abs(hash(t)) % 10000
            g = torch.Generator().manual_seed(h)
            out.append(torch.randn(self._d, generator=g))
        return torch.stack(out, dim=0)


class TestTobitAndKVText(unittest.TestCase):
    def test_key_value_text_prefixes_string_leaves(self):
        cfg, _ = get_configs("small", arch="multipole_doc")
        cfg.use_spatial = False
        cfg.use_key_value_text = True
        lm = _RecordingLM(d=384)
        model = DocumentTransformer(cfg, lm).eval()

        parser = JSONParser()
        leaves = parser.parse({"element": "I", "crystal_system": "cubic", "target": 1.0}, [], [], [], [])
        t_idx = next(i for i, lv in enumerate(leaves) if lv.path[-1] == "target")
        leaves[t_idx].is_masked = True
        batched_leaves, _, pad_mask, bi = collate_fn([(leaves, {t_idx: (1.0, "number")}, {})], max_tokens=32)

        with torch.no_grad():
            model(batched_leaves, pad_mask, bias_indices=bi)

        self.assertIn("element: I", lm.seen_texts)
        self.assertIn("crystal_system: cubic", lm.seen_texts)
        self.assertNotIn("I", lm.seen_texts)

    def test_tobit_l1_zero_grad_on_metals_and_leaky_grad_on_false_negatives(self):
        cfg, _ = get_configs("small", arch="multipole_doc")
        cfg.use_spatial = False
        cfg.numeric_loss = "tobit_l1"
        cfg.hl_gauss_weight = 0.0
        cfg.multi_mask_k = 4
        cfg.dropout = 0.0
        lm = _RecordingLM(d=384)
        model = DocumentTransformer(cfg, lm)
        model.set_target_scaler(shift=1.0, scale=2.0)
        # Mode at 0.0 (lower bound), 40% mass -> mode_z = -0.5
        model.set_target_mode(mode_value=0.0, mode_fraction=0.40, is_lower_boundary=True)
        self.assertTrue(bool(model.decode_head.mode_active.item()))
        self.assertAlmostEqual(model.decode_head.mode_z.item(), -0.5, places=6)

        # Force latent predictions well below mode_z (-2.0 < -0.5)
        with torch.no_grad():
            model.decode_head.multi_mask_w.zero_()
            model.decode_head.multi_mask_b.fill_(-2.0)
            if model.decode_head.multi_mask_mlp_out is not None:
                model.decode_head.multi_mask_mlp_out.zero_()

        parser = JSONParser()
        # Case 1: True metal (y=0.0) with latent z=-2.0 <= mode_z -> EXACT zero loss & zero grad!
        lv_metal = parser.parse({"a": 1.0, "target": 0.0}, [], [], [], [])
        ti_m = next(i for i, lv in enumerate(lv_metal) if lv.path[-1] == "target")
        lv_metal[ti_m].value_type = "mask"
        bl, bm, pm, bi = collate_fn([(lv_metal, {ti_m: (0.0, "number")}, {})], max_tokens=16)
        out = model(bl, pm, bias_indices=bi)
        self.assertIsNotNone(model._last_multi_mask_state)
        loss_metal = model.compute_loss(out, bl, bm)
        self.assertAlmostEqual(loss_metal.item(), 0.0, places=6)
        loss_metal.backward()
        self.assertAlmostEqual(model.decode_head.multi_mask_b.grad.abs().max().item(), 0.0, places=6)

        # Inference snaps exactly to 0.000000!
        with torch.no_grad():
            pred_metal = model.predict_masked_numbers(out, [(0, ti_m)]).item()
        self.assertAlmostEqual(pred_metal, 0.0, places=6)

        # Case 2: False-negative semiconductor (y=2.0) with latent z=-2.0 < mode_z -> NON-ZERO leaky grad!
        model.zero_grad()
        lv_semi = parser.parse({"a": 1.0, "target": 2.0}, [], [], [], [])
        ti_s = next(i for i, lv in enumerate(lv_semi) if lv.path[-1] == "target")
        lv_semi[ti_s].value_type = "mask"
        bl2, bm2, pm2, bi2 = collate_fn([(lv_semi, {ti_s: (2.0, "number")}, {})], max_tokens=16)
        out2 = model(bl2, pm2, bias_indices=bi2)
        self.assertIsNotNone(model._last_multi_mask_state)
        loss_semi = model.compute_loss(out2, bl2, bm2)
        self.assertGreater(loss_semi.item(), 0.1)
        loss_semi.backward()
        # Gradient wrt multi_mask_b must be negative (pushing z UP toward z_true = +0.5)
        self.assertLess(model.decode_head.multi_mask_b.grad.mean().item(), -1e-3)

    def test_tobit_l1_inactive_when_mode_not_at_lower_bound(self):
        cfg, _ = get_configs("small", arch="multipole_doc")
        cfg.use_spatial = False
        cfg.numeric_loss = "tobit_l1"
        lm = _RecordingLM(d=384)
        model = DocumentTransformer(cfg, lm)
        model.set_target_scaler(shift=1.0, scale=2.0)
        model.set_target_mode(mode_value=1.0, mode_fraction=0.30, is_lower_boundary=False)
        self.assertFalse(bool(model.decode_head.mode_active.item()))


if __name__ == "__main__":
    unittest.main()
