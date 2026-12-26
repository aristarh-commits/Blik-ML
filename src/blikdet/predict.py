"""Распознавание на обычных фото: картинки с рамками и файл predictions.json в формате COCO."""

import json
import time
from pathlib import Path

import cv2
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn

from .data import read_image

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
COLORS = ("#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080", "#9a6324", "#800000", "#808000", "#000075")


def list_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    found = sorted(p for p in source.rglob("*") if p.suffix.lower() in SUFFIXES)
    if not found:
        raise FileNotFoundError(f"в {source} нет изображений")
    return found


def new_draft(names: list[str]) -> dict:
    """Пустая разметка в формате COCO."""
    return {"images": [], "annotations": [], "categories": [{"id": k, "name": n} for k, n in enumerate(names)]}


def add_photo(draft: dict, name: str, image, table) -> None:
    """Добавляет фото и найденное на нём. Строки table: x1, y1, x2, y2, уверенность, класс."""
    number = len(draft["images"])
    height, width = image.shape[:2]
    draft["images"].append({"id": number, "file_name": name, "width": width, "height": height})
    for x1, y1, x2, y2, score, label in table.tolist():
        box = [round(v, 1) for v in (x1, y1, x2 - x1, y2 - y1)]
        draft["annotations"].append({
            "id": len(draft["annotations"]) + 1, "image_id": number, "category_id": int(label), "bbox": box,
            "area": round(box[2] * box[3], 1), "iscrowd": 0, "score": round(score, 3),
        })  # fmt: skip


@torch.inference_mode()
def predict(model: nn.Module, names: list[str], source: str | Path, output: str | Path,
            threshold: float = 0.4) -> dict:  # fmt: skip
    """Обрабатывает файл или папку. predictions.json можно загрузить в программу разметки как черновик."""
    from .evaluate import Canvas, find  # программе контроля изделий эти библиотеки не нужны

    source, output = Path(source), Path(output)
    root = source if source.is_dir() else source.parent
    device = next(model.parameters()).device
    result = new_draft(names)
    seconds = 0.0
    for path in list_images(source):
        image = read_image(path)
        started = time.perf_counter()
        canvas = Canvas.of(image, model.image_size, model.stretch)
        table = canvas.restore(find(model, canvas.image[None].to(device))[0])
        seconds += time.perf_counter() - started
        table = table[table[:, 4] >= threshold]

        name = path.relative_to(root)
        add_photo(result, name.as_posix(), image, table)
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        draw(image, table, names).save(target)
    (output / "predictions.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(result['images'])} фото, {len(result['annotations'])} объектов, "
          f"{1000 * seconds / len(result['images']):.0f} мс на фото; результат в {output}")  # fmt: skip
    return result


def draw(image, table, names: list[str]) -> Image.Image:
    picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    pen = ImageDraw.Draw(picture)
    line = max(round(max(picture.size) / 400), 2)
    font = _font(max(round(max(picture.size) / 50), 12))
    for x1, y1, x2, y2, score, label in table.tolist():
        color = COLORS[int(label) % len(COLORS)]
        pen.rectangle((x1, y1, x2, y2), outline=color, width=line)
        text = f"{names[int(label)]} {score:.2f}"
        left, top, right, bottom = pen.textbbox((x1 + line, y1 + line), text, font=font)
        pen.rectangle((left - line, top - line, right + line, bottom + line), fill=color)
        pen.text((x1 + line, y1 + line), text, fill="white", font=font)
    return picture


def _font(size: int) -> ImageFont.ImageFont:
    """Шрифт с кириллицей. Встроенный в Pillow её не содержит, поэтому сначала ищется системный."""
    for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "NotoSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)
