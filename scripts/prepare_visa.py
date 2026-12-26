"""Готовит набор дефектов VisA (Amazon, CC BY 4.0) к обучению: маски превращаются в рамки одного класса «дефект».

Скачать: https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar (1,9 ГБ), распаковать в папку.
Запуск:  python scripts/prepare_visa.py data/visa data/visa/coco --unseen cashew pcb4

Из каждого вида изделий 30 снимков с дефектом и 30 без идут в проверку. Виды из --unseen в обучение не попадают:
на них видно, как модель справится с незнакомым изделием.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

TEST = 30  # снимков каждого рода от каждого изделия
GOOD = 20  # снимков без дефекта от каждого изделия в обучении


def read(task: tuple[Path, str, str]) -> dict:
    root, name, mask = task
    boxes = []
    width, height = Image.open(root / name).size
    if mask:
        defect = (cv2.imread(str(root / mask), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
        side = max(width, height)
        gap = max(round(0.015 * side), 3)  # части ближе 1,5 % стороны кадра считаются одним дефектом
        count, areas = cv2.connectedComponents(cv2.dilate(defect, np.ones((gap, gap), np.uint8)))
        for i in range(1, count):
            y, x = np.nonzero((areas == i) & (defect > 0))
            boxes.append([int(v) for v in (x.min(), y.min(), np.ptp(x) + 1, np.ptp(y) + 1)])
        visible = [b for b in boxes if (b[2] * b[3]) ** 0.5 >= side / 128]  # крошки мельче 5 px на входе сети
        boxes = visible or [max(boxes, key=lambda b: b[2] * b[3])]
    return {"file_name": name, "width": width, "height": height, "boxes": boxes}


def write(path: Path, photos: list[dict]) -> None:
    images, annotations = [], []
    for k, photo in enumerate(photos):
        images.append({"id": k, **{n: photo[n] for n in ("file_name", "width", "height")}})
        for box in photo["boxes"]:
            annotations.append({"id": len(annotations) + 1, "image_id": k, "category_id": 1, "bbox": box,
                                "area": box[2] * box[3], "iscrowd": 0})  # fmt: skip
    content = {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "дефект"}]}
    path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    print(f"{path.name}: {len(images)} фото, с дефектами {sum(bool(p['boxes']) for p in photos)}, рамок {len(annotations)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--unseen", nargs="*", default=[], help="изделия, которых не будет в обучении")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    products = sorted(p.parent.name for p in args.source.glob("*/image_anno.csv"))
    unknown = set(args.unseen) - set(products)
    if unknown or not products:
        raise SystemExit(f"в {args.source} нет изделий: {', '.join(sorted(unknown)) or 'папка пуста'}")
    train, test = [], []
    rng = np.random.default_rng(0)
    with ProcessPoolExecutor() as pool:
        for product in products:
            with (args.source / product / "image_anno.csv").open() as table:
                rows = list(csv.DictReader(table))
            bad = rng.permutation([r["image"] for r in rows if r["mask"]])
            good = rng.permutation([r["image"] for r in rows if not r["mask"]])
            masks = {r["image"]: r["mask"] for r in rows}
            chosen = [*bad, *good[: TEST + GOOD]]
            photos = list(pool.map(read, [(args.source, str(n), masks[n]) for n in chosen], chunksize=8))
            held_out = photos[:TEST] + photos[len(bad) : len(bad) + TEST]
            rest = photos[TEST : len(bad)] + photos[len(bad) + TEST :]
            write(args.output / f"test-{product}.json", held_out)
            if product in args.unseen:
                write(args.output / f"train-{product}.json", rest)
            else:
                train += rest
                test += held_out
    write(args.output / "train.json", train)
    write(args.output / "test.json", test)


if __name__ == "__main__":
    main()
