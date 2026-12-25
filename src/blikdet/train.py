"""Цикл обучения: рецепт из TOML, разогрев, усреднение весов, проверка, продолжение после остановки."""

import dataclasses
import json
import math
import time
import tomllib
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .checkpoint import load_matching, save
from .data import AugmentConfig, CocoAnnotations, TrainingSet, collate
from .evaluate import ValidationSet, evaluate
from .losses import DetectionLoss, LossConfig
from .model import Detector
from .optim import build_optimizer

NOMINAL_BATCH = 64  # на такой пакет рассчитаны weight_decay и накопление градиента


@dataclass(frozen=True)
class DataConfig:
    train_images: str
    train_annotations: str
    val_images: str
    val_annotations: str


@dataclass(frozen=True)
class Recipe:
    size: str
    epochs: int
    batch: int = 128
    image_size: int = 640
    learning_rate: float = 0.01
    final_fraction: float = 0.01  # во сколько раз скорость падает к концу, линейно
    momentum: float = 0.937
    weight_decay: float = 0.0005
    muon: float = 0.5
    sgd: float = 0.5
    class_lr_scale: float = 1.0
    warmup_epochs: float = 1.0
    warmup_momentum: float = 0.8
    warmup_bias_lr: float = 0.1
    plain_epochs: int = 10  # последние эпохи без склейки изображений
    evaluate_every: int = 1
    seed: int = 0
    loss: LossConfig = field(default_factory=LossConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)

    def learner(self, classes: int) -> "OwnLearner":
        return OwnLearner(self, classes)


def load_recipe(path: str | Path):
    """Рецепт собственной сети (Recipe) или, если в файле kind = "dfine", дообучения D-FINE (FineTune)."""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    kind = raw.pop("kind", "blikdet")
    if "augment" in raw:
        raw["augment"] = AugmentConfig(**raw["augment"])
    if "loss" in raw:
        raw["loss"] = LossConfig(**raw["loss"])
    if kind == "dfine":
        from .dfine import FineTune

        return FineTune(**raw)
    return Recipe(**raw)


def load_data_config(path: str | Path) -> DataConfig:
    return DataConfig(**tomllib.loads(Path(path).read_text(encoding="utf-8")))


class AveragedModel:
    """Скользящее среднее весов. В начале обновляется быстро, потом почти не меняется."""

    def __init__(self, model: nn.Module):
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        rate = 1 - 0.9999 * (1 - math.exp(-self.updates / 2000))
        pairs = zip(self.model.state_dict().values(), model.state_dict().values())
        mine, new = zip(*((a, b) for a, b in pairs if a.is_floating_point()))
        torch._foreach_lerp_(list(mine), list(new), rate)


class OwnLearner:
    """Обучение собственной сети: две головы, MuSGD, ProgLoss."""

    kind = "blikdet"
    gradient_limit = 10.0

    def __init__(self, recipe: Recipe, classes: int):
        self.recipe, self.model = recipe, Detector(recipe.size, classes)
        self.criterion = DetectionLoss(recipe.loss)
        self.accumulate = max(round(NOMINAL_BATCH / recipe.batch), 1)

    def load(self, path: str | Path) -> list[str]:
        return load_matching(self.model, path)

    def optimizer(self) -> torch.optim.Optimizer:
        r = self.recipe
        weight_decay = r.weight_decay * r.batch * self.accumulate / NOMINAL_BATCH
        return build_optimizer(self.model, r.learning_rate, r.momentum, weight_decay, r.muon, r.sgd, r.class_lr_scale)

    def start_epoch(self, epoch: int) -> None:
        self.criterion.set_progress(epoch / max(self.recipe.epochs - 1, 1))

    def set_rates(self, optimizer: torch.optim.Optimizer, epoch: int, step: int, warmup_steps: int) -> None:
        r = self.recipe
        decay = 1 - epoch / r.epochs * (1 - r.final_fraction)
        ready = min(step / warmup_steps, 1.0) if warmup_steps else 1.0
        for group in optimizer.param_groups:
            start = r.warmup_bias_lr if group["is_bias"] else 0.0
            group["lr"] = start + (group["base_lr"] * decay - start) * ready
            group["momentum"] = r.warmup_momentum + (r.momentum - r.warmup_momentum) * ready

    def loss(self, images: Tensor, table: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        with torch.autocast(images.device.type, torch.bfloat16, enabled=mixed_precision(images.device)):
            predictions = self.model(images)
        return self.criterion(predictions, table, images.shape[-2:])


def mixed_precision(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


def train(recipe, data: DataConfig, output: str | Path, weights: str | Path | None = None,
          resume: bool = False, device: str | None = None, workers: int = 8, log_every: int = 50) -> dict:  # fmt: skip
    """Обучает модель по рецепту Recipe или FineTune.

    В output появляются last.pt (для продолжения), best.pt (веса) и metrics.jsonl.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    last, best = output / "last.pt", output / "best.pt"
    if last.exists() and not resume:
        raise FileExistsError(f"в {output} уже есть обучение: укажите resume или другую папку")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(recipe.seed)

    annotations = CocoAnnotations(data.train_annotations, data.train_images)
    held_out = CocoAnnotations(data.val_annotations, data.val_images)
    if annotations.names != held_out.names:
        raise ValueError("классы в обучающей и проверочной разметке различаются")
    learner = recipe.learner(len(annotations.names))
    model = learner.model
    training_set = TrainingSet(annotations, recipe.image_size, recipe.augment, model.stretch)
    validation_set = ValidationSet(held_out, recipe.image_size, model.stretch)
    if weights and not resume:
        missing = learner.load(weights)
        print(f"веса из {weights}: с нуля начинают {len(missing)} тензоров из {len(model.state_dict())}")
    model.to(device, memory_format=torch.channels_last)

    optimizer, average = learner.optimizer(), AveragedModel(model)
    first_epoch, top = 0, -1.0
    if resume:
        state = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        average.model.load_state_dict(state["average"])
        average.updates = state["updates"]
        optimizer.load_state_dict(state["optimizer"])
        first_epoch, top = state["epoch"] + 1, state["best"]

    steps = max(len(training_set) // recipe.batch, 1)
    warmup_steps = round(min(recipe.warmup_epochs, recipe.epochs - 1) * steps)
    print(f"{device}: {len(training_set)} изображений, {steps} шагов в эпохе")
    metrics = {}
    for epoch in range(first_epoch, recipe.epochs):
        torch.manual_seed(recipe.seed + epoch)  # продолжение после остановки повторит те же примеры
        if epoch >= recipe.epochs - recipe.plain_epochs:
            training_set.augment = dataclasses.replace(recipe.augment, mosaic=0.0, mixup=0.0, copy_paste=0.0)
        loader = DataLoader(training_set, recipe.batch, shuffle=True, num_workers=workers, collate_fn=collate,
                            drop_last=len(training_set) >= recipe.batch, pin_memory=device.type == "cuda")  # fmt: skip
        learner.start_epoch(epoch)
        model.train()
        started, sums = time.time(), {}
        for i, (images, targets) in enumerate(loader):
            step = epoch * steps + i
            learner.set_rates(optimizer, epoch, step, warmup_steps)
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last).float() / 255
            loss, parts = learner.loss(images, targets.to(device, non_blocking=True))
            loss.backward()
            if (i + 1) % learner.accumulate == 0 or i + 1 == len(loader):  # остаток эпохи не переносится в следующую
                norm = nn.utils.clip_grad_norm_(model.parameters(), learner.gradient_limit)
                if not torch.isfinite(norm):
                    raise FloatingPointError(f"градиент не число на эпохе {epoch}, шаге {i}: обучение остановлено")
                optimizer.step()
                optimizer.zero_grad()
                average.update(model)
            sums = {k: sums.get(k, 0) + v for k, v in parts.items()}
            if (i + 1) % log_every == 0:
                line = ", ".join(f"{k} {float(v) / (i + 1):.3f}" for k, v in sums.items())
                print(f"эпоха {epoch + 1}/{recipe.epochs}, шаг {i + 1}/{steps}: {line}", flush=True)

        record = {"epoch": epoch + 1, **{k: round(float(v) / steps, 4) for k, v in sums.items()}}
        record["train_seconds"] = round(time.time() - started, 1)
        final = epoch + 1 == recipe.epochs
        if final or (epoch + 1) % recipe.evaluate_every == 0:
            metrics = evaluate(average.model, validation_set, "one", max(recipe.batch // 2, 1), workers)
            record |= metrics
            if metrics["mAP"] > top:
                top = metrics["mAP"]
                save({"kind": learner.kind, "size": recipe.size, "names": annotations.names, "metrics": metrics,
                      "image_size": recipe.image_size, "model": average.model.state_dict()}, best)  # fmt: skip
        state = {"epoch": epoch, "best": top, "updates": average.updates, "recipe": dataclasses.asdict(recipe)}
        save({**state, "model": model.state_dict(), "average": average.model.state_dict(),
              "optimizer": optimizer.state_dict()}, last)  # fmt: skip
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)
    return metrics
