import pytest
import torch

from blikdet import Detector
from blikdet.cli import complexity

# Целевые значения YOLO26: параметры при обучении, млн параметров и млрд FLOPs рабочей модели
TARGETS = {
    "n": (2_572_280, 2.4, 5.5),
    "s": (10_009_784, 9.5, 20.9),
    "m": (21_896_248, 20.4, 68.4),
    "l": (26_299_704, 24.8, 86.8),
    "x": (58_993_368, 55.7, 194.4),
}


@pytest.mark.parametrize("size", TARGETS)
def test_complexity_matches_reference(size):
    training, parameters, flops = TARGETS[size]
    assert sum(p.numel() for p in Detector(size).parameters()) == training
    found = complexity(size)
    assert (round(found[0] / 1e6, 1), round(found[1] / 1e9, 1)) == (parameters, flops)


@pytest.mark.parametrize("mode", ["one", "many"])
def test_deployment_copy_gives_same_answer(mode):
    model = Detector("n", 3).train()
    model(torch.rand(4, 3, 64, 96))  # нормализация накопила статистику
    model.eval()
    images = torch.rand(2, 3, 64, 96)
    with torch.no_grad():
        expected, found = model(images, mode), model.for_deployment(mode)(images, mode)
    assert expected.logits.shape == (2, 8 * 12 + 4 * 6 + 2 * 3, 3)
    torch.testing.assert_close(found.logits, expected.logits, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(found.boxes(), expected.boxes(), atol=1e-3, rtol=1e-4)


def test_deployment_copy_rejects_removed_head():
    with pytest.raises(ValueError, match="удалена"):
        Detector("n", 1).for_deployment("one")(torch.zeros(1, 3, 64, 64), "many")


def test_one_to_one_head_does_not_train_backbone():
    model = Detector("n", 2).train()
    model(torch.rand(2, 3, 64, 64))["one"].logits.sum().backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert model.head_one.class_branch[0][-1].weight.grad is not None
