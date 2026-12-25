"""Операции с рамками. Формат везде один: (x1, y1, x2, y2) в пикселях входа сети."""

import math

import torch
from torch import Tensor


def distances_to_boxes(points: Tensor, distances: Tensor) -> Tensor:
    """Рамки по точке и расстояниям от неё до левой, верхней, правой и нижней сторон."""
    left_top, right_bottom = distances.chunk(2, -1)
    return torch.cat((points - left_top, points + right_bottom), -1)


def boxes_to_distances(points: Tensor, boxes: Tensor) -> Tensor:
    left_top, right_bottom = boxes.chunk(2, -1)
    return torch.cat((points - left_top, right_bottom - points), -1)


def complete_iou(a: Tensor, b: Tensor, eps: float = 1e-7) -> Tensor:
    """CIoU попарно по строкам: IoU минус штрафы за сдвиг центров и разницу пропорций (arXiv:1911.08287)."""
    a_min, a_max = a[..., :2], a[..., 2:]
    b_min, b_max = b[..., :2], b[..., 2:]
    a_size, b_size = a_max - a_min, b_max - b_min

    overlap = (torch.minimum(a_max, b_max) - torch.maximum(a_min, b_min)).clamp(min=0).prod(-1)
    union = a_size.prod(-1) + b_size.prod(-1) - overlap
    iou = overlap / (union + eps)

    enclosing = torch.maximum(a_max, b_max) - torch.minimum(a_min, b_min)
    diagonal = enclosing.square().sum(-1) + eps
    shift = (a_min + a_max - b_min - b_max).square().sum(-1) / 4

    angle_a = torch.atan(a_size[..., 0] / (a_size[..., 1] + eps))
    angle_b = torch.atan(b_size[..., 0] / (b_size[..., 1] + eps))
    aspect = (angle_a - angle_b).square() * (4 / math.pi**2)
    with torch.no_grad():
        weight = aspect / (1 - iou + aspect + eps)
    return iou - shift / diagonal - weight * aspect
