import json

import numpy as np

from blikdet.data import CocoAnnotations
from blikdet.evaluate import inspection


def make(tmp_path, bad, good):
    images = [{"id": 100 + k, "file_name": f"{k}.jpg", "width": 10, "height": 10} for k in range(bad + good)]
    boxes = [{"id": k + 1, "image_id": 100 + k, "category_id": 1, "bbox": [1, 1, 5, 5], "area": 25, "iscrowd": 0}
             for k in range(bad)]  # fmt: skip
    file = tmp_path / "a.json"
    file.write_text(json.dumps({"images": images, "annotations": boxes, "categories": [{"id": 1, "name": "d"}]}))
    return CocoAnnotations(file, tmp_path)


def test_inspection_counts_whole_photos(tmp_path):
    annotations = make(tmp_path, bad=4, good=10)
    scores = {0: [0.9, 0.2], 1: [0.6], 2: [0.35], 4: [0.5, 0.1], 5: [0.3]}  # у брака №3 ничего не найдено
    table = np.array([[100 + k, 0, 0, 1, 1, s, 1] for k, found in scores.items() for s in found])
    strict, loose = inspection(annotations, table, alarms=(0.0, 0.1))
    assert strict == {"threshold": 0.5, "false_alarms": 0.0, "caught": 0.5}
    assert loose == {"threshold": 0.3, "false_alarms": 0.1, "caught": 0.75}


def test_inspection_needs_good_and_bad_photos(tmp_path):
    empty = np.zeros((0, 7))
    assert inspection(make(tmp_path, 3, 0), empty) == []
    assert inspection(make(tmp_path, 0, 3), empty) == []
    assert inspection(make(tmp_path, 1, 1), empty)[0]["caught"] == 0
