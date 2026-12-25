"""Делит одну разметку COCO на обучающую и проверочную."""

import json
from collections import Counter
from pathlib import Path

import numpy as np


def split(annotation_file: str | Path, output: str | Path, share: float = 0.2, seed: int = 0) -> None:
    """Пишет train.json и val.json. Фото делятся случайно, но одинаково при каждом запуске."""
    raw = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
    images = sorted(raw["images"], key=lambda i: i["id"])
    count = round(len(images) * share)
    if not 0 < count < len(images):
        raise ValueError(f"{len(images)} фото нельзя поделить с долей {share}")
    chosen = {images[i]["id"] for i in np.random.default_rng(seed).permutation(len(images))[:count]}

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, held_out in (("train", False), ("val", True)):
        annotations = [a for a in raw["annotations"] if (a["image_id"] in chosen) == held_out]
        part = {**raw, "images": [i for i in images if (i["id"] in chosen) == held_out], "annotations": annotations}
        (output / f"{name}.json").write_text(json.dumps(part, ensure_ascii=False), encoding="utf-8")
        counts[name] = Counter(a["category_id"] for a in annotations)
        print(f"{name}: {len(part['images'])} фото, {len(annotations)} объектов")
    for category in raw["categories"]:
        train, val = counts["train"][category["id"]], counts["val"][category["id"]]
        warning = "" if train and val else "  <- нет примеров в одной из частей"
        print(f"  {category['name']}: {train} / {val}{warning}")
