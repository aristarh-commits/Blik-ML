import torch

from blikdet import Detector
from blikdet.boxes import boxes_to_distances, complete_iou, distances_to_boxes
from blikdet.losses import DetectionLoss, LossConfig, assign


def points_8px(side=64):
    axis = torch.arange(side // 8) * 8 + 4.0
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((x, y), -1).view(-1, 2)


def run(targets, boxes=None, scores=None, images=1, **changes):
    points = points_8px()
    options = dict(candidates=10, one_to_one=False, small_side=8.0, small_side_as=16.0) | changes
    if boxes is None:  # каждая точка предсказывает рамку 24x24 вокруг себя
        boxes = torch.cat((points - 12, points + 12), 1).expand(images, -1, -1)
    if scores is None:
        scores = torch.full((images, len(points), 2), 0.5)
    return points, assign(scores, boxes, points, torch.tensor(targets), **options)


def test_iou_and_distances():
    a = torch.tensor([[0.0, 0, 10, 10]])
    assert complete_iou(a, a).item() > 0.9999
    assert complete_iou(a, a + 20).item() < 0
    point = torch.tensor([[3.0, 4]])
    torch.testing.assert_close(distances_to_boxes(point, boxes_to_distances(point, a)), a)


def test_positives_lie_inside_their_object_and_image():
    targets = [[1.0, 1, 4, 4, 36, 36], [0, 0, 24, 24, 60, 60]]
    points, found = run(targets, images=2)
    assert len(found.point) > 2
    for image, point, target in zip(found.image, found.point, found.target):
        row = targets[target]
        assert image == row[0]
        x, y = points[point]
        assert row[2] < x < row[4] and row[3] < y < row[5]


def test_one_to_one_gives_single_point_per_object():
    _, found = run([[0.0, 0, 0, 0, 30, 30], [0, 1, 32, 32, 62, 62]], one_to_one=True, candidates=7)
    assert sorted(found.target.tolist()) == [0, 1]


def test_shared_point_goes_to_object_with_larger_iou():
    # вложенные объекты претендуют на одни и те же точки
    points, found = run([[0.0, 0, 0, 0, 64, 64], [0, 1, 20, 20, 44, 44]], candidates=64)
    assert found.point.unique().numel() == found.point.numel()
    center = ((points - 32).abs() <= 4).all(1).nonzero().flatten()
    owners = {int(p): int(t) for p, t in zip(found.point, found.target)}
    assert all(owners[int(p)] == 1 for p in center)


def test_tiny_object_gets_points_only_with_stal():
    tiny = [[0.0, 0, 6.5, 6.5, 9.5, 9.5]]  # 3x3 пикселя между центрами ячеек
    assert len(run(tiny)[1].point) > 0
    assert len(run(tiny, small_side=0.0)[1].point) == 0


def test_best_point_quality_equals_best_iou():
    points, found = run([[0.0, 0, 8, 8, 32, 32]])
    boxes = torch.cat((points - 12, points + 12), 1)[found.point]
    best = complete_iou(boxes, torch.tensor([[8.0, 8, 32, 32]])).max()
    torch.testing.assert_close(found.quality.max(), best, atol=1e-4, rtol=0)


def test_progressive_weights():
    loss = DetectionLoss(LossConfig(many_start=0.8, many_end=0.1))
    weights = []
    for progress in (0.0, 0.5, 1.0):
        loss.set_progress(progress)
        weights.append((round(loss.many_weight, 3), round(loss.one_weight, 3)))
    assert weights == [(0.8, 0.2), (0.45, 0.55), (0.1, 0.9)]
    fixed = DetectionLoss(LossConfig(progressive=False))
    fixed.set_progress(0.7)
    assert (fixed.many_weight, fixed.one_weight) == (1.0, 1.0)


def test_images_without_objects_still_train_classifier():
    model = Detector("n", 2).train()
    total, parts = DetectionLoss()(model(torch.rand(2, 3, 64, 64)), torch.zeros(0, 6), (64, 64))
    total.backward()
    assert parts["box"] == 0 and parts["l1"] == 0 and parts["cls"] > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_loss_scales_with_batch_but_not_with_target_order():
    torch.manual_seed(0)
    model = Detector("n", 2).eval()
    with torch.no_grad():
        predictions = {m: model(torch.rand(2, 3, 64, 64), m) for m in ("many", "one")}
    targets = torch.tensor([[0.0, 0, 2, 2, 30, 30], [1, 1, 10, 10, 60, 50], [0, 1, 30, 30, 62, 62]])
    first = DetectionLoss()(predictions, targets, (64, 64))[0]
    second = DetectionLoss()(predictions, targets[[2, 1, 0]], (64, 64))[0]
    torch.testing.assert_close(first, second)


def test_mixed_precision_matches_full_precision():
    """На видеокарте сеть считает в bf16, а ошибка — всегда в fp32."""
    torch.manual_seed(0)
    model, images = Detector("n", 2).train(), torch.rand(2, 3, 128, 128)
    targets = torch.tensor([[0.0, 0, 10, 10, 90, 80], [1, 1, 40, 30, 120, 120]])
    results = []
    for enabled in (False, True):
        with torch.autocast("cpu", torch.bfloat16, enabled=enabled):
            predictions = model(images)
        assert predictions["one"].logits.dtype == (torch.bfloat16 if enabled else torch.float32)
        loss = DetectionLoss()(predictions, targets, (128, 128))[0]
        model.zero_grad()
        loss.backward()
        assert loss.dtype == torch.float32
        assert all(p.grad.dtype == torch.float32 and p.grad.isfinite().all() for p in model.parameters())
        results.append(loss.detach())
    torch.testing.assert_close(results[0], results[1], rtol=0.05, atol=0)
