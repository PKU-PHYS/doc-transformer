"""
Hybrid Muon + AdamW optimizer for DocumentTransformer.

Muon (MomentUm Orthogonalized by Newton-Schulz) applies spectral-norm steepest
descent to 2D hidden weight matrices (Transformer attention & FFN projections),
with Moonlight RMS-matched scaling `0.2 * sqrt(max(rows, cols))` so Muon updates
match AdamW RMS dynamics cleanly.

All non-2D parameters, embeddings, path encoder, structural bias encoder, and
decode heads use standard decoupled AdamW inside the SAME PyTorch Optimizer
instance so cosine LR schedules, gradient clipping, and checkpoint resume work
transparently.
"""

import math
import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate orthogonalization of a 2D matrix G via 5-step quintic Newton-Schulz."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = G.dtype
    compute_dtype = torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    X = G.to(compute_dtype)

    transposed = False
    if X.size(0) > X.size(1):
        X = X.mT
        transposed = True

    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.mT
    return X.to(orig_dtype)


class HybridMuonAdamW(Optimizer):
    """
    Unified Optimizer supporting per-group `use_muon: bool`.

    Groups with `use_muon=True` use Nesterov momentum + quintic Newton-Schulz
    orthogonalization + Moonlight RMS matching (`0.2 * sqrt(max(m, n))`) +
    decoupled weight decay.

    Groups with `use_muon=False` use standard decoupled AdamW.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: tuple = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            use_muon=False,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = group.get("use_muon", False)
            lr = group["lr"]
            wd = group["weight_decay"]

            if use_muon:
                momentum = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.ndim != 2:
                        raise ValueError(f"Muon group requires 2D tensors, got shape {tuple(g.shape)}")
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    update = g.add(buf, alpha=momentum) if nesterov else buf
                    ortho = zeropower_via_newtonschulz5(update, steps=ns_steps)
                    # Moonlight RMS-matched scale: RMS(ortho) = 1/sqrt(max(m, n)) -> 0.2
                    rms_scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho, alpha=-lr * rms_scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    state["step"] += 1
                    step = state["step"]

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1 ** step
                    bc2 = 1.0 - beta2 ** step
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss
