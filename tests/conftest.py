import json

import cv2
import numpy as np
import pytest


def inside(polygon, width, height):
    """Маска пикселей, центры которых лежат в выпуклом многоугольнике. Точнее, чем cv2.fillPoly."""
    x, y = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    sides = [
        (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        for (ax, ay), (bx, by) in zip(polygon, polygon[1:] + polygon[:1])
    ]
    return np.all(np.array(sides) >= 0, 0) | np.all(np.array(sides) <= 0, 0)


@pytest.fixture
def shapes_dataset(tmp_path):
    """Набор в формате COCO: на сером фоне красные прямоугольники и зелёные восьмиугольники."""

    def build(count: int = 8, seed: int = 0, side: tuple[int, int] = (40, 110)):
        rng = np.random.default_rng(seed)
        root = tmp_path / f"set{seed}"
        root.mkdir()
        images, annotations = [], []
        for i in range(count):
            w, h = int(rng.integers(200, 320)), int(rng.integers(200, 320))
            canvas = np.full((h, w, 3), 114, np.uint8)
            for k in range(2):
                bw, bh = rng.integers(*side, size=2)
                x = int(rng.integers(0, w // 2 - 5)) if k == 0 else int(rng.integers(w // 2, w - 20))
                y = int(rng.integers(0, h - 30))
                bw = int(min(bw, (w // 2 if k == 0 else w) - x - 1))
                bh = int(min(bh, h - y - 1))
                if k == 0:
                    polygon = [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]
                    color = (0, 0, 255)
                else:
                    c = min(bw, bh) // 3  # срез углов; острых вершин нет, они тоньше пикселя и не видны
                    polygon = [(x + c, y), (x + bw - c, y), (x + bw, y + c), (x + bw, y + bh - c),
                               (x + bw - c, y + bh), (x + c, y + bh), (x, y + bh - c), (x, y + c)]  # fmt: skip
                    color = (0, 255, 0)
                canvas[inside(polygon, w, h)] = color
                # категории с пропусками в номерах, как в COCO
                annotations.append({"id": len(annotations) + 1, "image_id": 10 + i, "category_id": (3, 7)[k],
                                    "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0,
                                    "segmentation": [[float(v) for p in polygon for v in p]]})  # fmt: skip
            cv2.imwrite(str(root / f"{i}.png"), canvas)
            images.append({"id": 10 + i, "file_name": f"{i}.png", "width": w, "height": h})
        categories = [{"id": 3, "name": "rectangle"}, {"id": 7, "name": "octagon"}]
        file = root / "annotations.json"
        file.write_text(json.dumps({"images": images, "annotations": annotations, "categories": categories}))
        return file, root

    return build
