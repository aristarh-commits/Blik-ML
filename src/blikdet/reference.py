"""Контроль по годным образцам: брак для обучения не нужен.

Метод — PatchCore (Roth et al., «Towards Total Recall in Industrial Anomaly Detection», CVPR 2022). Готовая сеть
описывает каждый участок фото набором признаков. Модель запоминает участки годных изделий, а на новом фото ищет
те, что не похожи ни на один из запомненных. Сама сеть не обучается, поэтому хватает процессора.
"""

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import save
from .data import read_image
from .predict import add_photo, draw, list_images, new_draft
from .third_party.dfine import HGNetv2

URL = "https://github.com/Peterande/storage/releases/download/dfinev1.0/PPHGNetV2_B4_stage1.pth"
SHA256 = "a72ad8d32902c90f5fa07f642034955d0ed9149c46d4d97f0e2ec36344d24bea"

BANK = 8000  # сколько участков хранит модель
CANDIDATES = 60000  # из скольких участков они выбираются
PEAK = 0.003  # оценка фото — среднее по этой доле самых непохожих участков
FOLDS = 5
LEAST_PHOTOS = 10


class Reference(nn.Module):
    """Запомненные участки годных изделий и граница между годным и браком."""

    def __init__(self, image_size: int = 896, bank: int = BANK):
        super().__init__()
        if image_size % 32 or image_size < 256:
            raise ValueError(f"размер входа {image_size} должен делиться на 32 и быть не меньше 256")
        self.image_size = image_size
        self.backbone = HGNetv2("B4", use_lab=False, return_idx=[1, 2], freeze_at=-1, freeze_norm=False,
                                pretrained=False)  # fmt: skip
        self.backbone.stages = self.backbone.stages[:3]  # последняя ступень не используется
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("deviation", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("bank", torch.zeros(bank, sum(self.backbone._out_channels[1:3])))
        self.register_buffer("threshold", torch.tensor(float("inf")))

    def describe(self, image: np.ndarray) -> torch.Tensor:
        """Признаки участков фото BGR: (высота, ширина, признаки). Участок — 1/56 стороны при входе 896."""
        size = (self.image_size, self.image_size)
        image = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(image).to(self.bank.device).permute(2, 0, 1)[None].float() / 255
        fine, coarse = self.backbone(((x - self.mean) / self.deviation).contiguous(memory_format=torch.channels_last))
        levels = [F.avg_pool2d(level, 3, 1, 1) for level in (fine, coarse)]  # участок вместе с соседями
        levels[0] = F.interpolate(levels[0], coarse.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([F.normalize(level, dim=1) for level in levels], 1)[0].permute(1, 2, 0)

    def compare(self, patches: torch.Tensor, bank: torch.Tensor | None = None) -> torch.Tensor:
        """Расстояние от каждого участка до самого похожего из запомненных."""
        bank = self.bank if bank is None else bank
        closest = [(part @ bank.T).amax(1) for part in patches.flatten(0, 1).split(1024)]
        # длина каждого вектора — корень из двух: он склеен из двух единичных
        return (4 - 2 * torch.cat(closest)).clamp(min=0).sqrt().view(patches.shape[:2])


def grade(heat: torch.Tensor) -> float:
    """Оценка фото целиком: чем больше, тем сильнее оно отличается от годных."""
    count = max(int(PEAK * heat.numel()), 1)
    return float(heat.flatten().topk(count).values.mean())


def select(candidates: torch.Tensor, count: int) -> torch.Tensor:
    """Самые разные участки: каждый следующий — самый далёкий от уже выбранных. Возвращает их номера."""
    if len(candidates) <= count:
        return torch.arange(len(candidates), device=candidates.device)
    generator = torch.Generator().manual_seed(0)
    # случайная проекция почти не меняет расстояний, а считается в 12 раз быстрее
    points = candidates @ torch.randn(candidates.shape[1], 128, generator=generator).to(candidates) / 128**0.5
    squares = (points * points).sum(1)
    distance = torch.full_like(squares, float("inf"))
    chosen, newest = [], torch.zeros((), dtype=torch.long, device=candidates.device)
    for _ in range(count):
        chosen.append(newest)
        distance = torch.minimum(distance, squares + squares[newest] - 2 * (points @ points[newest]))
        newest = distance.argmax()
    return torch.stack(chosen)


def fetch_backbone(path: str | Path) -> None:
    """Скачивает основу HGNetv2-B4, обученную на ImageNet (из материалов авторов D-FINE)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.hub.download_url_to_file(URL, str(path), hash_prefix=SHA256)


@torch.inference_mode()
def learn(source: str | Path, backbone: str | Path, output: str | Path, false_alarms: float = 0.03,
          image_size: int = 896, device: str = "cpu") -> Reference:  # fmt: skip
    """Запоминает годные изделия из папки и подбирает границу.

    Граница такая, чтобы ошибочно забраковать долю false_alarms годных. Каждое фото при этом сравнивается
    с памятью, в которой его самого нет: иначе оно выглядело бы идеальным и граница вышла бы слишком строгой.
    """
    paths = list_images(Path(source))
    if len(paths) < LEAST_PHOTOS:
        raise ValueError(f"в {source} {len(paths)} фото, нужно хотя бы {LEAST_PHOTOS}, а лучше от 50")
    if not 0 <= false_alarms < 1:
        raise ValueError("доля ложных тревог должна быть от 0 до 1")
    model = Reference(image_size)
    weights = torch.load(backbone, map_location="cpu", weights_only=True)
    model.backbone.load_state_dict({k: v for k, v in weights.items() if not k.startswith("stages.3.")})
    model = model.eval().to(device, memory_format=torch.channels_last)

    generator = torch.Generator().manual_seed(0)
    portion = -(-CANDIDATES // len(paths))
    pieces = []
    for path in paths:
        patches = model.describe(read_image(path)).flatten(0, 1)
        pieces.append(patches[torch.randperm(len(patches), generator=generator)[:portion].to(device)])
    owner = torch.arange(len(paths)).repeat_interleave(torch.tensor([len(p) for p in pieces])).to(device)
    candidates = torch.cat(pieces)
    fold = torch.randperm(len(paths), generator=generator) % FOLDS
    grades = []
    for k in range(FOLDS):
        others = candidates[fold.to(device)[owner] != k]
        bank = others[select(others, BANK)]
        for i in (fold == k).nonzero().flatten().tolist():
            grades.append(grade(model.compare(model.describe(read_image(paths[i])), bank)))
    model.bank = candidates[select(candidates, BANK)]
    model.threshold.fill_(float(np.quantile(grades, 1 - false_alarms)))

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    state["bank"] = state["bank"].half()  # вдвое меньше файл, на оценки не влияет
    save({"kind": "reference", "image_size": image_size, "model": state}, output)
    print(f"{len(paths)} годных фото, запомнено {len(model.bank)} участков, граница {float(model.threshold):.3f}; {output}")
    return model


def load_reference(path: str | Path) -> Reference:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("kind") != "reference":
        raise ValueError(f"{path} — не модель по годным образцам: её создаёт команда learn")
    model = Reference(saved["image_size"], len(saved["model"]["bank"]))
    model.load_state_dict(saved["model"])
    return model.eval()


def regions(heat: np.ndarray, threshold: float, width: int, height: int) -> np.ndarray:
    """Рамки вокруг непохожих участков: x1, y1, x2, y2, во сколько раз превышена граница, класс 0."""
    count, areas = cv2.connectedComponents((heat > threshold).astype(np.uint8))
    scale = np.array([width / heat.shape[1], height / heat.shape[0]])
    rows = []
    for k in range(1, count):
        y, x = np.nonzero(areas == k)
        rows.append([*(scale * (x.min(), y.min())), *(scale * (x.max() + 1, y.max() + 1)), heat[y, x].max() / threshold, 0])
    return np.array(rows, np.float64).reshape(-1, 6)


@torch.inference_mode()
def inspect(model: Reference, source: str | Path, output: str | Path) -> list[dict]:
    """Проверяет фото: картинки с отмеченными местами, report.csv для таблиц и predictions.json для разметки."""
    source, output = Path(source), Path(output)
    root = source if source.is_dir() else source.parent
    names, threshold = ["отклонение"], float(model.threshold)
    draft, report, seconds = new_draft(names), [], 0.0
    for path in list_images(source):
        image = read_image(path)
        started = time.perf_counter()
        heat = model.compare(model.describe(image)).float().cpu()
        excess = grade(heat) / threshold
        seconds += time.perf_counter() - started
        height, width = image.shape[:2]
        found = regions(heat.numpy(), threshold, width, height) if excess > 1 else np.zeros((0, 6))
        name = path.relative_to(root)
        add_photo(draft, name.as_posix(), image, found)
        report.append({"фото": name.as_posix(), "решение": "брак" if excess > 1 else "годное",
                       "отклонение": round(excess, 3)})  # fmt: skip
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        draw(image, found, names).save(target)
    (output / "predictions.json").write_text(json.dumps(draft, ensure_ascii=False, indent=1), encoding="utf-8")
    # метка в начале файла, точка с запятой и десятичная запятая — для русского Excel
    with (output / "report.csv").open("w", encoding="utf-8-sig", newline="") as file:
        table = csv.DictWriter(file, list(report[0]), delimiter=";")
        table.writeheader()
        table.writerows({**row, "отклонение": str(row["отклонение"]).replace(".", ",")} for row in report)
    rejected = sum(row["решение"] == "брак" for row in report)
    print(f"{len(report)} фото: брак {rejected}, годных {len(report) - rejected}, "
          f"{1000 * seconds / len(report):.0f} мс на фото; результат в {output}")  # fmt: skip
    return report
