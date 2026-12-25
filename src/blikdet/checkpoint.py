"""Файлы весов. Один формат для собственной сети и D-FINE: kind, size, names, image_size, model."""

from pathlib import Path

import torch
from torch import nn

from .model import Detector


def save(content: dict, path: Path) -> None:
    """Сначала пишет рядом, потом переименовывает: обрыв не испортит прежний файл."""
    draft = path.with_suffix(".tmp")
    torch.save(content, draft)
    draft.replace(path)


def load_matching(model: nn.Module, path: str | Path) -> list[str]:
    """Берёт из файла все тензоры подходящего размера. Возвращает имена тех, что остались случайными."""
    saved = torch.load(path, map_location="cpu", weights_only=True)["model"]
    own = model.state_dict()
    fitting = {k: v for k, v in saved.items() if k in own and own[k].shape == v.shape}
    if not fitting:
        raise ValueError(f"в {path} нет ни одного подходящего тензора: проверьте вид и размер модели")
    model.load_state_dict(fitting, strict=False)
    return sorted(own.keys() - fitting.keys())


def load_detector(path: str | Path, image_size: int | None = None) -> tuple[nn.Module, list[str]]:
    """Обученная модель и названия классов. Размер входа берётся из файла, если не задан другой."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    image_size = image_size or saved["image_size"]
    if saved["kind"] == "dfine":
        from .dfine import DFine  # только здесь: собственной сети D-FINE не нужна

        model = DFine(saved["size"], len(saved["names"]), image_size)
    else:
        model = Detector(saved["size"], len(saved["names"]))
        model.image_size = image_size
    model.load_state_dict(saved["model"])
    return model.eval(), saved["names"]
