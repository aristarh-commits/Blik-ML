"""Обучающая часть: какие точки за какой объект отвечают и как считается ошибка."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .boxes import boxes_to_distances, complete_iou
from .model import Prediction

# Разметка пакета — таблица (M, 6): номер изображения, класс, x1, y1, x2, y2 в пикселях.


@dataclass(frozen=True)
class LossConfig:
    box: float = 7.5  # вес CIoU
    cls: float = 0.5  # вес классификации
    l1: float = 6.0  # вес L1 по расстояниям до сторон
    many_candidates: int = 10  # точек на объект у головы «один ко многим»
    one_candidates: int = 7  # из скольких кандидатов выбирает голова «один к одному»
    # ProgLoss: вес головы «один ко многим» линейно меняется от start до end.
    # Если расписание выключено, обе головы всё время имеют вес 1.
    progressive: bool = True
    many_start: float = 0.8
    many_end: float = 0.1
    # STAL: сторона короче small_side при подборе точек считается равной small_side_as (пиксели).
    small_side: float = 8.0
    small_side_as: float = 16.0


class Assignment(NamedTuple):
    """P положительных точек: изображение, точка, строка разметки и желаемая уверенность."""

    image: Tensor
    point: Tensor
    target: Tensor
    quality: Tensor


@torch.no_grad()
def assign(
    scores: Tensor,
    boxes: Tensor,
    points: Tensor,
    targets: Tensor,
    candidates: int,
    one_to_one: bool,
    small_side: float,
    small_side_as: float,
    alpha: float = 0.5,
    beta: float = 6.0,
) -> Assignment:
    """Task-Aligned назначение (arXiv:2108.07755) с поправкой STAL для мелких объектов.

    Объекты всего пакета лежат одной таблицей (M, A) без выравнивания по изображениям,
    поэтому память не зависит от самого «населённого» кадра.
    """
    num_images, num_points = scores.shape[:2]
    num_targets = len(targets)
    if num_targets == 0:
        empty = torch.zeros(0, dtype=torch.long, device=scores.device)
        return Assignment(empty, empty, empty, scores.new_zeros(0))
    image, label, truth = targets[:, 0].long(), targets[:, 1].long(), targets[:, 2:]

    # Точка годится, если лежит внутри объекта. Мелкий объект может не накрыть ни одной точки, его расширяем.
    center, side = (truth[:, :2] + truth[:, 2:]) / 2, truth[:, 2:] - truth[:, :2]
    side = torch.where(side < small_side, small_side_as, side)
    inside = ((points[None] - center[:, None]).abs() < side[:, None] / 2).all(-1)

    # Качество пары «объект — точка» учитывает и класс, и рамку. Вне объекта оно -1.
    t, p = inside.nonzero(as_tuple=True)
    pair_iou = complete_iou(truth[t], boxes[image[t], p]).clamp(min=0)
    pair_quality = scores[image[t], p, label[t]] ** alpha * pair_iou**beta
    iou = scores.new_zeros(num_targets, num_points)
    iou[t, p] = pair_iou
    quality = torch.full_like(iou, -1.0)
    quality[t, p] = pair_quality

    best = quality.topk(min(candidates, num_points), 1).indices
    chosen = torch.zeros_like(inside).scatter_(1, best, True) & inside

    # Точка принадлежит одному объекту. Если претендентов несколько, она достаётся объекту с наибольшим IoU.
    rows = image[:, None].expand(-1, num_points)
    index = torch.arange(num_targets, device=image.device)[:, None].expand(-1, num_points)

    def first_target(mask: Tensor) -> Tensor:
        nobody = torch.full((num_images, num_points), num_targets, device=image.device)
        return nobody.scatter_reduce_(0, rows, torch.where(mask, index, num_targets), "amin")

    claims = torch.zeros(num_images, num_points, dtype=torch.long, device=image.device)
    claims.scatter_add_(0, rows, chosen.long())
    top_iou = iou.new_zeros(num_images, num_points).scatter_reduce_(0, rows, iou, "amax")
    owner = torch.where(claims > 1, first_target(iou == top_iou[image]), first_target(chosen))
    owned = owner[image] == index

    if one_to_one:
        winner = torch.where(owned, quality, -1.0).argmax(1, keepdim=True)
        owned &= torch.zeros_like(owned).scatter_(1, winner, True)

    # Лучшая точка объекта должна выдать уверенность, равную его лучшему IoU, остальные — пропорционально меньше.
    quality = quality.clamp(min=0) * owned
    peak_quality = quality.amax(1)
    peak_iou = (iou * owned).amax(1)
    t, p = owned.nonzero(as_tuple=True)
    return Assignment(image[t], p, t, quality[t, p] * peak_iou[t] / (peak_quality[t] + 1e-9))


class DetectionLoss:
    """Ошибка двух голов вместе. Возвращает сумму для обратного прохода и части головы «один к одному» для журнала."""

    def __init__(self, config: LossConfig = LossConfig()):
        self.config = config
        self.many_weight, self.one_weight = 1.0, 1.0
        self.set_progress(0.0)

    def set_progress(self, progress: float) -> None:
        """progress — доля пройденного обучения от 0 до 1."""
        c = self.config
        if c.progressive:
            self.many_weight = c.many_start + (c.many_end - c.many_start) * min(max(progress, 0.0), 1.0)
            self.one_weight = 1.0 - self.many_weight

    def __call__(
        self, predictions: dict[str, Prediction], targets: Tensor, image_size: tuple[int, int]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        many = self.head_loss(predictions["many"], targets, image_size, self.config.many_candidates, False)
        one = self.head_loss(predictions["one"], targets, image_size, self.config.one_candidates, True)
        total = self.many_weight * sum(many.values()) + self.one_weight * sum(one.values())
        # множитель — размер пакета: настройки скорости обучения рассчитаны на сумму, а не на среднее
        return total * len(predictions["one"].logits), {k: v.detach() for k, v in one.items()}

    def head_loss(
        self, prediction: Prediction, targets: Tensor, image_size: tuple[int, int], candidates: int, one_to_one: bool
    ) -> dict[str, Tensor]:
        c = self.config
        logits, boxes, points = prediction.logits.float(), prediction.boxes(), prediction.points
        image, point, target, quality = assign(
            logits.sigmoid(), boxes, points, targets, candidates, one_to_one, c.small_side, c.small_side_as
        )
        norm = quality.sum().clamp(min=1)

        wanted = torch.zeros_like(logits)
        wanted[image, point, targets[target, 1].long()] = quality
        cls = F.binary_cross_entropy_with_logits(logits, wanted, reduction="sum") / norm

        found, truth = boxes[image, point], targets[target, 2:]
        box = ((1 - complete_iou(found, truth)) * quality).sum() / norm

        height, width = image_size
        scale = boxes.new_tensor((width, height, width, height))
        gap = boxes_to_distances(points[point], found) - boxes_to_distances(points[point], truth)
        l1 = ((gap / scale).abs().mean(-1) * quality).sum() / norm
        return {"box": c.box * box, "cls": c.cls * cls, "l1": c.l1 * l1}
