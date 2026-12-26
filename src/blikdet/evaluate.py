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
from torch import Tensor, nn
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


def canvas_shape(width: int, height: int, size: int, stretch: bool) -> tuple[int, int]:
    """Высота и ширина входа сети для изображения width x height."""
    if stretch:
        return size, size
    ratio, step = size / max(width, height), STRIDES[-1]
    fitted = (min(math.ceil(side * ratio), size) for side in (height, width))
    # полшага запаса, чтобы объекты у края не прижимались к границе
    return tuple(math.ceil(side / step + 0.5) * step for side in fitted)


@dataclass
class Canvas:
    """Изображение, подготовленное для сети, и всё нужное, чтобы вернуть рамки в исходные пиксели."""

    image: Tensor
    ratio: np.ndarray
    offset: tuple[int, int]
    original: tuple[int, int]  # ширина и высота
    index: int = 0

    @classmethod
    def of(cls, image: np.ndarray, size: int, stretch: bool, index: int = 0) -> "Canvas":
        original = image.shape[1::-1]
        height, width = canvas_shape(*original, size, stretch)
        image, ratio = fit(image, size, stretch)
        h, w = image.shape[:2]
        top, left = (height - h) // 2, (width - w) // 2
        canvas = np.full((height, width, 3), FILL, np.uint8)
        canvas[top : top + h, left : left + w] = image
        return cls(torch.from_numpy(canvas[..., ::-1].transpose(2, 0, 1).copy()), ratio, (left, top), original, index)

    def restore(self, found: Tensor) -> np.ndarray:
        """Таблица (N, 6): x1, y1, x2, y2 в пикселях исходного изображения, оценка, класс."""
        table = found.cpu().double().numpy()
        boxes = (table[:, :4].reshape(-1, 2, 2) - self.offset) / self.ratio
        table[:, :4] = boxes.clip(0, self.original).reshape(-1, 4)
        return table


def find(model: nn.Module, images: Tensor, mode: Mode = "one") -> list[Tensor]:
    """Рамки на пакете изображений uint8. D-FINE отдаёт их сразу, собственной сети нужен отбор."""
    images = images.float() / 255
    with torch.autocast(images.device.type, torch.bfloat16, enabled=images.device.type == "cuda"):
        prediction = model(images, mode) if isinstance(model, Detector) else model(images)
    if not isinstance(prediction, Prediction):
        return prediction
    return select_top(prediction) if mode == "one" else suppress(prediction)


class ValidationSet(Dataset):
    """Изображения без искажений, поля добавлены только до кратности шагу сети."""

    def __init__(self, annotations: CocoAnnotations, size: int = 640, stretch: bool = False):
        self.annotations, self.size, self.stretch = annotations, size, stretch

    def canvas(self, i: int) -> tuple[int, int]:
        return canvas_shape(*self.annotations.sizes[i], self.size, self.stretch)

    def batches(self, batch_size: int) -> list[list[int]]:
        """В пакет попадают только изображения с одинаковым холстом."""
        groups = defaultdict(list)
        for i in range(len(self)):
            groups[self.canvas(i)].append(i)
        return [g[k : k + batch_size] for g in groups.values() for k in range(0, len(g), batch_size)]

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, i: int) -> Canvas:
        return Canvas.of(self.annotations.image(i), self.size, self.stretch, i)


@torch.inference_mode()
def detect(model: nn.Module, dataset: ValidationSet, mode: Mode = "one", batch_size: int = 32,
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
        images = torch.stack([item.image for item in items]).to(device)
        for item, found in zip(items, find(model, images, mode)):
            table = item.restore(found)
            table[:, 2:4] -= table[:, :2]
            image_id = np.full((len(table), 1), annotations.image_ids[item.index])
            rows.append(np.hstack((image_id, table[:, :5], categories[table[:, 5].astype(int), None])))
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


def evaluate(model: nn.Module, dataset: ValidationSet, mode: Mode = "one", batch_size: int = 32,
             workers: int = 0) -> dict[str, float]:  # fmt: skip
    training = model.training
    detections = detect(model.eval(), dataset, mode, batch_size, workers)
    model.train(training)
    return score(dataset.annotations, detections)


def inspection(annotations: CocoAnnotations, detections: np.ndarray,
               alarms: tuple[float, ...] = (0.0, 0.05, 0.1)) -> list[dict[str, float]]:  # fmt: skip
    """Контроль качества целыми фото: брак — если нашёлся хотя бы один дефект.

    Для каждой допустимой доли ложных тревог на годных фото — порог уверенности и доля пойманного брака.
    Пусто, если в разметке нет годных или бракованных фото.
    """
    best = np.zeros(len(annotations))
    position = {int(i): k for k, i in enumerate(annotations.image_ids)}
    np.maximum.at(best, [position[int(i)] for i in detections[:, 0]], detections[:, 5])
    bad = np.diff(annotations.object_start) > 0
    if bad.all() or not bad.any():
        return []
    good = np.sort(best[~bad])[::-1]
    rows = []
    for share in alarms:
        threshold = good[int(share * len(good))]  # тревога, если уверенность строго выше
        rows.append({"threshold": float(threshold), "false_alarms": float((good > threshold).mean()),
                     "caught": float((best[bad] > threshold).mean())})  # fmt: skip
    return rows
