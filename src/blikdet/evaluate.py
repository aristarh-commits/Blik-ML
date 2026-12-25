"""Проверка качества на разметке COCO: mAP считает официальный pycocotools."""

import contextlib
import io
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import batched_nms

from .data import FILL, CocoAnnotations, fit
from .model import STRIDES, Detector, Mode, Prediction

METRICS = ("mAP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")


def select_top(prediction: Prediction, limit: int = 300) -> list[Tensor]:
    """Готовые рамки головы «один к одному»: просто самые уверенные. Строка — x1, y1, x2, y2, оценка, класс."""
    scores = prediction.logits.float().sigmoid()
    boxes = prediction.boxes()
    points = scores.amax(-1).topk(min(limit, scores.shape[1])).indices
    index = points[..., None]
    scores = scores.gather(1, index.expand(-1, -1, scores.shape[-1]))
    boxes = boxes.gather(1, index.expand(-1, -1, 4))
    best, flat = scores.flatten(1).topk(points.shape[1])
    row, label = flat // scores.shape[-1], flat % scores.shape[-1]
    boxes = boxes.gather(1, row[..., None].expand(-1, -1, 4))
    return list(torch.cat((boxes, best[..., None], label[..., None]), -1))


def suppress(prediction: Prediction, threshold: float = 0.001, iou: float = 0.7, limit: int = 300) -> list[Tensor]:
    """Рамки головы «один ко многим» после NMS отдельно по каждому классу."""
    results = []
    for scores, boxes in zip(prediction.logits.float().sigmoid(), prediction.boxes()):
        point, label = (scores > threshold).nonzero(as_tuple=True)
        score = scores[point, label]
        if len(score) > 30_000:
            score, top = score.topk(30_000)
            point, label = point[top], label[top]
        keep = batched_nms(boxes[point], score, label, iou)[:limit]
        results.append(torch.cat((boxes[point[keep]], score[keep, None], label[keep, None]), 1))
    return results


@dataclass
class _Canvas:
    image: Tensor
    ratio: np.ndarray
    offset: tuple[int, int]
    index: int


class ValidationSet(Dataset):
    """Изображения без искажений, поля добавлены только до кратности шагу сети."""

    def __init__(self, annotations: CocoAnnotations, size: int = 640):
        self.annotations, self.size = annotations, size

    def canvas(self, i: int) -> tuple[int, int]:
        w, h = self.annotations.sizes[i]
        ratio, step = self.size / max(w, h), STRIDES[-1]
        fitted = (min(math.ceil(side * ratio), self.size) for side in (h, w))
        # полшага запаса, чтобы объекты у края не прижимались к границе
        return tuple(math.ceil(side / step + 0.5) * step for side in fitted)

    def batches(self, batch_size: int) -> list[list[int]]:
        """В пакет попадают только изображения с одинаковым холстом."""
        groups = defaultdict(list)
        for i in range(len(self)):
            groups[self.canvas(i)].append(i)
        return [g[k : k + batch_size] for g in groups.values() for k in range(0, len(g), batch_size)]

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, i: int) -> _Canvas:
        image, ratio = fit(self.annotations.image(i), self.size)
        height, width = self.canvas(i)
        h, w = image.shape[:2]
        top, left = (height - h) // 2, (width - w) // 2
        canvas = np.full((height, width, 3), FILL, np.uint8)
        canvas[top : top + h, left : left + w] = image
        return _Canvas(torch.from_numpy(canvas[..., ::-1].transpose(2, 0, 1).copy()), ratio, (left, top), i)


@torch.inference_mode()
def detect(model: Detector, dataset: ValidationSet, mode: Mode = "one", batch_size: int = 32,
           workers: int = 0, subset: range | None = None) -> np.ndarray:  # fmt: skip
    """Таблица (K, 7) в формате pycocotools: image_id, x, y, w, h, оценка, category_id."""
    device = next(model.parameters()).device
    batches = dataset.batches(batch_size)
    if subset is not None:
        batches = [batches[i] for i in subset]
    loader = DataLoader(dataset, batch_sampler=batches, num_workers=workers, collate_fn=list,
                        pin_memory=False)  # fmt: skip
    annotations, rows = dataset.annotations, [np.zeros((0, 7))]
    categories = np.array(annotations.category_ids)
    for items in loader:
        images = torch.stack([item.image for item in items]).to(device).float() / 255
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            prediction = model(images, mode)
        for item, found in zip(items, select_top(prediction) if mode == "one" else suppress(prediction)):
            found = found.cpu().double().numpy()
            boxes = (found[:, :4].reshape(-1, 2, 2) - item.offset) / item.ratio
            boxes = boxes.clip(0, annotations.sizes[item.index]).reshape(-1, 4)
            boxes[:, 2:] -= boxes[:, :2]
            image_id = np.full((len(found), 1), annotations.image_ids[item.index])
            rows.append(np.hstack((image_id, boxes, found[:, 4:5], categories[found[:, 5].astype(int), None])))
    return np.concatenate(rows)


def score(annotations: CocoAnnotations, detections: np.ndarray) -> dict[str, float]:
    """Шесть показателей COCO в процентах. -1 значит, что объектов такого размера в разметке нет."""
    if not len(detections):
        return dict.fromkeys(METRICS, 0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO(str(annotations.annotation_file))
        run = COCOeval(truth, truth.loadRes(detections), "bbox")
        run.evaluate()
        run.accumulate()
        run.summarize()
    return {name: round(float(v) * 100, 2) if v >= 0 else -1.0 for name, v in zip(METRICS, run.stats)}


def evaluate(model: Detector, dataset: ValidationSet, mode: Mode = "one", batch_size: int = 32,
             workers: int = 0) -> dict[str, float]:  # fmt: skip
    training = model.training
    detections = detect(model.eval(), dataset, mode, batch_size, workers)
    model.train(training)
    return score(dataset.annotations, detections)
