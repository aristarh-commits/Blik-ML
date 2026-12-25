"""MuSGD: для свёрток складываются шаг Muon и шаг SGD, для остальных параметров — только SGD."""

from collections import defaultdict

import torch
from torch import Tensor, nn


def orthogonalize(matrices: Tensor, steps: int = 5) -> Tensor:
    """Приближает каждую матрицу (B, R, C) ближайшей ортогональной: сингулярные числа становятся около 1.

    Итерация Ньютона — Шульца с коэффициентами Muon (Keller Jordan, 2024).
    """
    x = matrices.float()
    wide = x.shape[-2] <= x.shape[-1]
    if not wide:
        x = x.mT
    x = x / (torch.linalg.matrix_norm(x, keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        x = 3.4445 * x + (-4.7750 * gram + 2.0315 * gram @ gram) @ x
    return (x if wide else x.mT).to(matrices.dtype)


class MuSGD(torch.optim.Optimizer):
    """Группа с muon > 0 получает оба шага, с muon = 0 — обычный SGD с моментом Нестерова."""

    def __init__(self, params, lr: float = 0.01, momentum: float = 0.9, weight_decay: float = 0.0,
                 muon: float = 0.0, sgd: float = 1.0):  # fmt: skip
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, muon=muon, sgd=sgd))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            if group["muon"]:
                self._muon_step(params, group)
            self._sgd_step(params, group)
        return loss

    def _buffers(self, params: list[Tensor], name: str) -> list[Tensor]:
        for p in params:
            if name not in self.state[p]:
                self.state[p][name] = torch.zeros_like(p)
        return [self.state[p][name] for p in params]

    def _muon_step(self, params: list[Tensor], group: dict) -> None:
        beta, grads = group["momentum"], [p.grad for p in params]
        average = self._buffers(params, "muon_average")
        torch._foreach_lerp_(average, grads, 1 - beta)
        ahead = torch._foreach_lerp(average, grads, 1 - beta)

        # матрицы одного размера обрабатываются одним пакетом
        by_shape = defaultdict(list)
        for p, update in zip(params, ahead):
            by_shape[update.flatten(1).shape].append((p, update))
        for items in by_shape.values():
            directions = orthogonalize(torch.stack([update.flatten(1) for _, update in items]))
            for (p, _), direction in zip(items, directions):
                p.add_(direction.view_as(p), alpha=-group["lr"] * group["muon"])

    def _sgd_step(self, params: list[Tensor], group: dict) -> None:
        beta, grads = group["momentum"], [p.grad for p in params]
        if group["weight_decay"]:
            grads = torch._foreach_add(grads, params, alpha=group["weight_decay"])
        velocity = self._buffers(params, "velocity")
        torch._foreach_mul_(velocity, beta)
        torch._foreach_add_(velocity, grads)
        torch._foreach_add_(params, torch._foreach_add(grads, velocity, alpha=beta), alpha=-group["lr"] * group["sgd"])


def build_optimizer(model: nn.Module, lr: float, momentum: float, weight_decay: float,
                    muon: float, sgd: float, class_lr_scale: float) -> MuSGD:  # fmt: skip
    """Muon, множитель sgd и затухание весов — только для свёрток. Ветви классов учатся в class_lr_scale раз быстрее.

    В группе лежат ещё base_lr (скорость до расписания) и is_bias (у смещений свой разогрев).
    """
    groups = defaultdict(list)
    for name, p in model.named_parameters():
        kind = "conv" if p.ndim == 4 else "bias" if name.endswith("bias") else "norm"
        groups[kind, "class_branch" in name].append(p)
    return MuSGD(
        [
            {
                "params": params,
                "lr": lr * (class_lr_scale if fast else 1.0),
                "base_lr": lr * (class_lr_scale if fast else 1.0),
                "weight_decay": weight_decay if kind == "conv" else 0.0,
                "muon": muon if kind == "conv" else 0.0,
                "sgd": sgd if kind == "conv" else 1.0,
                "is_bias": kind == "bias",
            }
            for (kind, fast), params in groups.items()
        ],
        momentum=momentum,
    )
