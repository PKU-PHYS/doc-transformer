import unittest
import torch

from config import get_configs
from model.decode_head import DecodeHead
from model.document_transformer import DocumentTransformer
from model.json_parser import JSONParser


class _DummyLM:
    def __init__(self, dim: int = 32):
        self._dim = dim

    def dim(self) -> int:
        return self._dim

    def encode(self, texts):
        out = []
        for t in texts:
            h = abs(hash(t)) % 10000
            g = torch.Generator().manual_seed(h)
            v = torch.randn(self._dim, generator=g)
            out.append(v / v.norm().clamp(min=1e-6))
        return torch.stack(out, dim=0)


class TestQuantileCRPSHurdle(unittest.TestCase):
    def test_strict_monotonicity_single_and_multiquery(self):
        for multi_k in (1, 8):
            cfg, _ = get_configs("small", arch="multipole_doc")
            cfg.d_model = 64
            cfg.n_layers = 2
            cfg.n_heads = 4
            cfg.d_ff = 128
            cfg.frozen_lm_dim = 32
            cfg.multi_mask_k = multi_k
            cfg.numeric_loss = "quantile_crps"
            head = DecodeHead(cfg)

            if multi_k > 1:
                x = torch.randn(10, multi_k, cfg.d_model)
                q, m = head.predict_quantiles_and_mode_normalized(x, is_multiquery=True)
                self.assertEqual(q.shape, (10, multi_k, 17))
                self.assertEqual(m.shape, (10, multi_k))
            else:
                x = torch.randn(10, cfg.d_model)
                q, m = head.predict_quantiles_and_mode_normalized(x, is_multiquery=False)
                self.assertEqual(q.shape, (10, 1, 17))
                self.assertEqual(m.shape, (10, 1))

            diffs = q[..., 1:] - q[..., :-1]
            self.assertTrue(torch.all(diffs >= 0.0).item(), f"Non-monotonic quantiles detected: min diff={diffs.min().item()}")

    def test_exact_bayes_l1_mixture_cdf_bisection(self):
        taus = (torch.arange(17, dtype=torch.float32) + 0.5) / 17.0
        # Case 1: Pure Uniform[0, 1] quantiles across K=4 identical members -> exact median = 0.5
        q_unif = taus.view(1, 1, 17).expand(1, 4, 17).clone()
        med_unif = DecodeHead.bayes_l1_from_quantile_mixture(q_unif, taus)
        self.assertAlmostEqual(float(med_unif[0]), 0.5, places=3)

        # Case 2: Left-boundary point mass at 0.0 with p = 0.65 -> exact median MUST snap to 0.0!
        q_pos = (1.0 + taus).view(1, 1, 17).expand(1, 4, 17).clone()  # Uniform[1, 2]
        p_high = torch.full((1, 4), 0.65)
        med_snap = DecodeHead.bayes_l1_from_quantile_mixture(
            q_pos, taus, mode_probs=p_high, mode_z=torch.tensor(0.0)
        )
        self.assertEqual(float(med_snap[0]), 0.0)

        # Case 3: Uncertain left-boundary point mass at 0.0 with p = 0.30, cont = Uniform[1, 2]:
        # F_mix(z) = 0.30 + 0.70 * (z - 1) = 0.50 => z* = 1 + 0.20 / 0.70 = 1.285714...
        p_mid = torch.full((1, 4), 0.30)
        med_unc = DecodeHead.bayes_l1_from_quantile_mixture(
            q_pos, taus, mode_probs=p_mid, mode_z=torch.tensor(0.0)
        )
        self.assertAlmostEqual(float(med_unc[0]), 1.0 + 0.20 / 0.70, places=3)

        # Case 4: Interior point mass at 1.5 with p = 0.40, cont = Uniform[1, 2]:
        # F_mix(1.5^-) = 0.60 * 0.5 = 0.30 < 0.5, F_mix(1.5) = 0.40 + 0.30 = 0.70 >= 0.5 => exact snap to 1.5!
        p_int = torch.full((1, 4), 0.40)
        med_int = DecodeHead.bayes_l1_from_quantile_mixture(
            q_pos, taus, mode_probs=p_int, mode_z=torch.tensor(1.5)
        )
        self.assertEqual(float(med_int[0]), 1.5)

    def test_zero_nan_all_mode_and_no_mode_batches(self):
        cfg, _ = get_configs("small", arch="multipole_doc")
        cfg.d_model = 64
        cfg.n_layers = 2
        cfg.n_heads = 4
        cfg.d_ff = 128
        cfg.frozen_lm_dim = 32
        cfg.multi_mask_k = 8
        cfg.numeric_loss = "quantile_crps"
        head = DecodeHead(cfg)
        head.set_target_scaler(shift=0.5, scale=1.5)
        head.set_target_mode(mode_value=0.0, mode_fraction=0.436)
        self.assertTrue(bool(head.mode_active.item()))

        for y_vals in (
            torch.zeros(6),                          # 100% mode batch -> must NEVER NaN
            torch.tensor([0.5, 1.2, 2.3, 3.1, 4.0, 0.8]),  # 0% mode batch
            torch.tensor([0.0, 0.0, 1.5, 0.0, 2.4, 3.0]),  # mixed batch
        ):
            x = torch.randn(6, 8, cfg.d_model, requires_grad=True)
            loss = head.compute_quantile_crps_loss(x, y_vals, is_multiquery=True)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_auto_mode_trigger_and_end_to_end_document_transformer(self):
        cfg, _ = get_configs("small", arch="multipole_doc")
        cfg.d_model = 64
        cfg.n_layers = 2
        cfg.n_heads = 4
        cfg.d_ff = 128
        cfg.frozen_lm_dim = 32
        cfg.use_spatial = False
        cfg.numeric_loss = "quantile_crps"

        model = DocumentTransformer(cfg, _DummyLM(32))
        model.set_target_scaler(shift=0.8, scale=2.0)

        # Smooth continuous dataset (<5% mode) -> hurdle stays OFF
        model.set_target_mode(mode_value=1.23, mode_fraction=0.002)
        self.assertFalse(bool(model.decode_head.mode_active.item()))

        # Zero-inflated dataset (43.6% mode) -> hurdle auto-activates
        model.set_target_mode(mode_value=0.0, mode_fraction=0.436)
        self.assertTrue(bool(model.decode_head.mode_active.item()))

        docs = [
            {"formula": "Si", "density": 2.33, "target": 1.12},
            {"formula": "Cu", "density": 8.96, "target": 0.0},
        ]
        batched = []
        tmasks = []
        ys = [1.12, 0.0]
        for doc, y in zip(docs, ys):
            leaves = JSONParser().parse(doc, [], [], [], [])
            m_idx = next(i for i, lf in enumerate(leaves) if lf.path[-1] == "target")
            leaves[m_idx].value_type = "mask"
            leaves[m_idx].value = None
            batched.append(leaves)
            tmasks.append({m_idx: (y, "number")})
        max_len = max(len(x) for x in batched)
        pad = torch.zeros((2, max_len), dtype=torch.bool)
        for b, lf in enumerate(batched):
            pad[b, len(lf):] = True

        out = model(batched, pad)
        loss = model.compute_loss(out, batched, tmasks)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()

        # Check state_dict roundtrip preserves mode_active / mode_value / mode_z
        sd = model.state_dict()
        model2 = DocumentTransformer(cfg, _DummyLM(32))
        model2.load_state_dict(sd)
        self.assertTrue(bool(model2.decode_head.mode_active.item()))
        self.assertAlmostEqual(float(model2.decode_head.mode_value.item()), 0.0, places=6)
        self.assertAlmostEqual(float(model2.decode_head.mode_z.item()), -0.4, places=6)

        model2.eval()
        with torch.no_grad():
            out2 = model2(batched, pad)
            pairs = [(b, next(iter(m.keys()))) for b, m in enumerate(tmasks)]
            preds = model2.predict_masked_numbers(out2, pairs)
            self.assertEqual(preds.shape, (2,))
            self.assertTrue(torch.isfinite(preds).all().item())


if __name__ == "__main__":
    unittest.main()
