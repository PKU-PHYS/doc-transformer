import unittest
import torch
from config import ModelConfig
from model.decode_head import DecodeHead
from model.document_transformer import DocumentTransformer
from model.json_parser import LeafNode
from model.token_embedding import TokenEmbedding
from train import fit_train_iqr_scaler


class _DummyFrozenLM:
    def __init__(self, lm_dim: int = 384):
        self._dim = lm_dim

    def dim(self) -> int:
        return self._dim

    def encode(self, texts):
        # Deterministic distinct embedding per text string
        rows = []
        for t in texts:
            g = torch.Generator().manual_seed(abs(hash(t)) % (2**31))
            rows.append(torch.randn(self._dim, generator=g))
        return torch.stack(rows, dim=0) if rows else torch.zeros((0, self._dim))


class _DummyLeaf:
    def __init__(self, val, vtype="number"):
        self.value = val
        self.value_type = vtype


class _DummyMatbenchDS:
    def __init__(self, targets):
        self._all_leaves = [[_DummyLeaf(1.0), _DummyLeaf(t)] for t in targets]
        self._target_indices = [1 for _ in targets]


class TestIQRLosses(unittest.TestCase):
    def test_fit_train_iqr_scaler_outliers_and_constant(self):
        ds = _DummyMatbenchDS([1.0, 2.0, 2.5, 3.0, 62.06])
        med, iqr, n = fit_train_iqr_scaler(ds)
        self.assertEqual(n, 5)
        self.assertAlmostEqual(med, 2.5, places=6)
        self.assertAlmostEqual(iqr, 1.0, places=6)

        ds_const = _DummyMatbenchDS([5.0, 5.0, 5.0, 5.0])
        med_c, iqr_c, _ = fit_train_iqr_scaler(ds_const)
        self.assertAlmostEqual(med_c, 5.0, places=6)
        self.assertAlmostEqual(iqr_c, 1.0, places=6)

    def test_u1_scale_invariance_and_bounded_outlier_grad(self):
        for scale_factor in [0.02, 1.0, 1e6]:
            torch.manual_seed(7)
            cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, numeric_loss="iqr_l1")
            model = DocumentTransformer(cfg, _DummyFrozenLM())
            raw_targets = [1.0 * scale_factor, 2.0 * scale_factor, 3.0 * scale_factor, 62.0 * scale_factor]
            med, iqr, _ = fit_train_iqr_scaler(_DummyMatbenchDS(raw_targets))
            model.set_target_scaler(med, iqr)

            out = torch.randn(4, 2, 32, requires_grad=True)
            masks = [{1: (t, "number")} for t in raw_targets]
            loss = model.compute_loss(out, [[], [], [], []], masks)
            loss.backward()
            if scale_factor == 0.02:
                base_loss = loss.item()
                base_preds_norm = (model.decode_head.predict_number(out[:, 1]) - med) / iqr
            else:
                self.assertAlmostEqual(loss.item(), base_loss, places=5)
                preds_norm = (model.decode_head.predict_number(out[:, 1]) - med) / iqr
                self.assertTrue(torch.allclose(preds_norm, base_preds_norm, atol=1e-5))

        # Check bounded +-1/N gradient w.r.t. z_hat even on 62.06 outlier
        cfg = ModelConfig(d_model=16, n_layers=1, n_heads=2, d_ff=32, numeric_loss="iqr_l1")
        head = DecodeHead(cfg)
        head.set_target_scaler(2.0, 0.9)
        x = torch.zeros(2, 16, requires_grad=True)
        z_hat = head.predict_number_normalized(x)
        z_hat.retain_grad()
        z_true = torch.tensor([(2.1 - 2.0) / 0.9, (62.06 - 2.0) / 0.9])
        loss = torch.nn.functional.l1_loss(z_hat, z_true)
        loss.backward()
        self.assertTrue(torch.allclose(z_hat.grad.abs(), torch.tensor([0.5, 0.5]), atol=1e-6))

    def test_u2_heteroscedastic_robust_l1_and_state_dict(self):
        torch.manual_seed(11)
        cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, numeric_loss="iqr_robust_l1")
        model = DocumentTransformer(cfg, _DummyFrozenLM())
        model.set_target_scaler(2.056, 0.912)

        out = torch.randn(2, 2, 32, requires_grad=True)
        masks = [{1: (2.1, "number")}, {1: (62.06, "number")}]
        loss = model.compute_loss(out, [[], []], masks)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        # Verify state_dict round-trip preserves target_shift and target_scale
        sd = model.state_dict()
        model2 = DocumentTransformer(cfg, _DummyFrozenLM())
        model2.load_state_dict(sd)
        self.assertAlmostEqual(model2.decode_head.target_shift.item(), 2.056, places=5)
        self.assertAlmostEqual(model2.decode_head.target_scale.item(), 0.912, places=5)
        x_test = torch.randn(3, 32)
        self.assertTrue(torch.allclose(
            model.decode_head.predict_number(x_test),
            model2.decode_head.predict_number(x_test),
            atol=1e-6,
        ))

    def test_iqr_smooth_l1_scale_invariance_and_zero_subgrad(self):
        cfg = ModelConfig(d_model=16, n_layers=1, n_heads=2, d_ff=32, numeric_loss="iqr_smooth_l1", iqr_smooth_beta=0.02)
        model = DocumentTransformer(cfg, _DummyFrozenLM())
        model.set_target_scaler(1.38, 0.88)
        out = torch.zeros(2, 2, 16, requires_grad=True)
        # At exact median (1.38) vs outlier (62.06): zero grad at exact match, +-0.5 bounded grad at outlier
        z_hat = model.decode_head.predict_number_normalized(out[:, 1])
        z_hat.retain_grad()
        z_true = torch.tensor([0.0, (62.06 - 1.38) / 0.88])
        loss = torch.nn.functional.smooth_l1_loss(z_hat, z_true, beta=0.02)
        loss.backward()
        self.assertAlmostEqual(abs(z_hat.grad[0].item()), 0.0, places=3)
        self.assertAlmostEqual(abs(z_hat.grad[1].item()), 0.5, places=5)

    def test_token_embedding_unique_path_dedup_equivalence(self):
        torch.manual_seed(17)
        cfg = ModelConfig(d_model=32, frozen_lm_dim=16, n_layers=1, n_heads=4, d_ff=64)
        embedder = TokenEmbedding(cfg)
        embedder.eval()
        lm = _DummyFrozenLM(lm_dim=16)

        leaves = [
            LeafNode(1.5, "number", ["doc", "composition", "ratio"], [0, 1, 0], [1, 2, 3], [0, 1, 0]),
            LeafNode(2.5, "number", ["doc", "composition", "ratio"], [0, 1, 0], [1, 2, 3], [0, 2, 0]),
            LeafNode("O", "string", ["doc", "composition", "element"], [0, 1, 0], [1, 2, 4], [0, 1, 0]),
            LeafNode("Ti", "string", ["doc", "composition", "element"], [0, 1, 0], [1, 2, 4], [0, 2, 0]),
            LeafNode("[MASK]", "mask", ["doc", "target"], [0, 0], [1, 5], [0, 0]),
        ]
        batched = embedder(leaves, lm)
        per_leaf = torch.cat([embedder([leaf], lm) for leaf in leaves], dim=0)
        self.assertTrue(torch.allclose(batched, per_leaf, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
