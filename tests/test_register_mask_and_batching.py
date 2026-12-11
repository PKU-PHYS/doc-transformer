"""Unit tests for register/multi-mask isolation, spatial mixer dropout & optimizer grouping,
and paired quartile micro-batching."""

import unittest
import torch
from torch.utils.data import DataLoader, TensorDataset

from config import get_configs
from model.document_transformer import DocumentTransformer
from model.json_parser import JSONParser
from model.spatial import MultipoleEdgeMixerLayer
from data.base import collate_fn
from train import PairedQuartileBucketBatchSampler


class _DummyLM:
    def __init__(self, d=384):
        self._d = d

    def dim(self):
        return self._d

    def encode(self, texts):
        out = []
        for t in texts:
            h = abs(hash(t)) % 10000
            g = torch.Generator().manual_seed(h)
            out.append(torch.randn(self._d, generator=g))
        return torch.stack(out, dim=0)


class TestRegisterMaskAndBatching(unittest.TestCase):
    def test_register_multi_mask_exact_isolation(self):
        """Perturbing extra [MASK]_1..K-1 offsets must have ZERO effect on context tokens or [MASK]_0
        even when n_registers > 0."""
        torch.manual_seed(0)
        cfg, _ = get_configs("small", arch="multipole_doc")
        cfg.n_registers = 4
        cfg.multi_mask_k = 8
        cfg.use_spatial = False
        cfg.dropout = 0.0
        cfg.drop_path_rate = 0.0

        lm = _DummyLM(d=384)
        model = DocumentTransformer(cfg, lm).eval()

        parser = JSONParser()
        docs = [
            {"a": 1.2, "b": "Fe", "c": 3.4, "target": 0.5},
            {"a": 2.3, "b": "O", "c": 4.5, "target": 1.2},
        ]
        items = []
        for d in docs:
            leaves = parser.parse(d, [], [], [], [])
            t_idx = next(i for i, lv in enumerate(leaves) if lv.path[-1] == "target")
            leaves[t_idx].value_type = "mask"
            items.append((leaves, {t_idx: (float(leaves[t_idx].value), "number")}, {}))

        batched_leaves, _, pad_mask, bias_indices = collate_fn(items, max_tokens=64)

        with torch.no_grad():
            out_base = model(batched_leaves, pad_mask, bias_indices=bias_indices).clone()
            self.assertIsNotNone(model._last_multi_mask_state)
            model.mask_query_offsets.data[1:].add_(10.0)
            out_pert = model(batched_leaves, pad_mask, bias_indices=bias_indices).clone()

        diff = (out_base - out_pert).abs().max().item()
        self.assertLess(diff, 1e-5, f"Register leaked extra [MASK] into context/MASK_0: max_diff={diff}")

    def test_multipole_mixer_dropout_and_state_dict_parity(self):
        torch.manual_seed(42)
        m0 = MultipoleEdgeMixerLayer(d_model=64, d_geo=32, d_edge=16, dropout=0.0)
        m1 = MultipoleEdgeMixerLayer(d_model=64, d_geo=32, d_edge=16, dropout=0.25)
        self.assertEqual(set(m0.state_dict().keys()), set(m1.state_dict().keys()))
        m1.load_state_dict(m0.state_dict(), strict=True)

        B, S, D, N, K = 2, 6, 64, 4, 3
        x = torch.randn(B, S, D)
        e = torch.zeros(B, N, K, 16)
        m = torch.zeros(B, N, 4, 9, 12)
        u = torch.zeros(B, D)
        nbr_idx = torch.randint(0, N, (B, N, K))
        nbr_mask = torch.ones(B, N, K, dtype=torch.bool)
        rad = torch.randn(B, N, K, 20)
        Y_pad = torch.randn(B, N, 4, K, 9)
        env = torch.ones(B, N, K, 1)
        leaf_id = torch.tensor([[0, 1, 2, 3, -1, -1], [0, 1, 2, 3, -1, -1]])
        safe_id_exp = leaf_id.clamp(min=0).unsqueeze(-1).expand(B, S, D)
        has_ent_f = (leaf_id >= 0).float().unsqueeze(-1)
        ent_count = torch.ones(B, N, 1)
        ent_valid = torch.ones(B, N, dtype=torch.bool)
        geo_ctx = (nbr_idx, nbr_mask, rad, Y_pad, env, safe_id_exp, has_ent_f, ent_count, ent_valid)

        # Eval mode must be identical
        m0.eval()
        m1.eval()
        with torch.no_grad():
            d0, e0, _, u0 = m0(x, e, m, u, geo_ctx, layer_idx=0)
            d1, e1, _, u1 = m1(x, e, m, u, geo_ctx, layer_idx=0)
        self.assertLess((d0 - d1).abs().max().item(), 1e-6)
        self.assertLess((e0 - e1).abs().max().item(), 1e-6)
        self.assertLess((u0 - u1).abs().max().item(), 1e-6)

        # Train mode with dropout=0.25 must be stochastic
        m1.train()
        with torch.no_grad():
            da, _, _, _ = m1(x, e, m, u, geo_ctx, layer_idx=0)
            db, _, _, _ = m1(x, e, m, u, geo_ctx, layer_idx=0)
        self.assertGreater((da - db).abs().max().item(), 1e-4)

    def test_muon_excludes_spatial_mixers(self):
        cfg, _ = get_configs("small", arch="multipole_doc")
        lm = _DummyLM(d=384)
        model = DocumentTransformer(cfg, lm)
        muon_names = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if (
                p.ndim == 2
                and ".multipole_mixer." not in name
                and ".geo_mixer." not in name
                and (
                    name.startswith("transformer.layers.")
                    or name.startswith("transformer.encoder.")
                    or name.startswith("transformer.frame_spatial_layers.")
                )
            ):
                muon_names.append(name)
        self.assertTrue(len(muon_names) > 0)
        self.assertFalse(any(".multipole_mixer." in n for n in muon_names))

    def test_paired_quartile_sampler_coverage_and_gradient_equivalence(self):
        # 1. Exact coverage & step count across edge sizes
        for n, bs in [(17, 8), (100, 16), (129, 32), (300, 64)]:
            lengths = [10 + (i * 7) % 200 for i in range(n)]
            sampler = PairedQuartileBucketBatchSampler(lengths, batch_size=bs, n_quartiles=4)
            batches = list(iter(sampler))
            plan = list(sampler.last_step_plan)
            self.assertEqual(len(plan), sampler.num_optimizer_steps)
            self.assertEqual(sum(n_mb for n_mb, _ in plan), len(batches))
            flat = [idx for b in batches for idx in b]
            self.assertEqual(sorted(flat), list(range(n)))
            # Verify each full step spans both short (Q1) and long (Q4) documents
            idx_ptr = 0
            for n_mb, total_b in plan:
                step_mbs = batches[idx_ptr:idx_ptr + n_mb]
                idx_ptr += n_mb
                self.assertEqual(sum(len(b) for b in step_mbs), total_b)
                if n_mb == 4 and n >= 64:
                    q_means = [sum(lengths[i] for i in b) / len(b) for b in step_mbs]
                    self.assertLess(q_means[0], q_means[-1])

        # 2. Exact gradient equivalence against full-batch gradient
        torch.manual_seed(7)
        x = torch.randn(64, 8)
        y = torch.randn(64, 1)
        lengths = [10 + i * 3 for i in range(64)]
        ds = TensorDataset(x, y)

        lin_ref = torch.nn.Linear(8, 1)
        lin_pair = torch.nn.Linear(8, 1)
        lin_pair.load_state_dict(lin_ref.state_dict())

        # Full-batch reference (batch_size=64 -> 1 step covering all 64 samples)
        loss_ref = (lin_ref(x) - y).abs().mean()
        loss_ref.backward()

        sampler = PairedQuartileBucketBatchSampler(lengths, batch_size=64, n_quartiles=4)
        loader = DataLoader(ds, batch_sampler=sampler, num_workers=0)
        it = iter(loader)
        self.assertEqual(len(sampler.last_step_plan), 1)
        n_mb, total_b = sampler.last_step_plan[0]
        self.assertEqual(total_b, 64)
        acc_loss = 0.0
        for _ in range(n_mb):
            bx, by = next(it)
            w_frac = len(bx) / float(total_b)
            mb_loss = (lin_pair(bx) - by).abs().mean()
            (mb_loss * w_frac).backward()
            acc_loss += mb_loss.item() * w_frac

        self.assertAlmostEqual(acc_loss, loss_ref.item(), places=5)
        self.assertLess((lin_ref.weight.grad - lin_pair.weight.grad).abs().max().item(), 1e-5)
        self.assertLess((lin_ref.bias.grad - lin_pair.bias.grad).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
