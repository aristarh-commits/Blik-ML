import torch

from blikdet import Detector
from blikdet.optim import MuSGD, build_optimizer, orthogonalize


def test_orthogonalize_flattens_singular_values():
    torch.manual_seed(0)
    for shape in ((3, 16, 64), (2, 64, 16)):
        values = torch.linalg.svdvals(orthogonalize(torch.randn(shape)))
        assert values.min() > 0.4 and values.max() < 1.3


def test_without_muon_equals_sgd():
    torch.manual_seed(0)
    a = torch.nn.Parameter(torch.randn(4, 3))
    b = torch.nn.Parameter(a.detach().clone())
    ours = MuSGD([a], lr=0.1, momentum=0.9, weight_decay=0.01)
    reference = torch.optim.SGD([b], lr=0.1, momentum=0.9, weight_decay=0.01, nesterov=True)
    for _ in range(4):
        for p, optimizer in ((a, ours), (b, reference)):
            optimizer.zero_grad()
            p.square().sum().backward()
            optimizer.step()
    torch.testing.assert_close(a, b)


def test_groups_cover_every_parameter_once():
    model = Detector("n", 2)
    optimizer = build_optimizer(model, 0.01, 0.9, 1e-3, muon=0.4, sgd=0.6, class_lr_scale=3.0)
    listed = [id(p) for g in optimizer.param_groups for p in g["params"]]
    assert sorted(listed) == sorted(id(p) for p in model.parameters())
    group_of = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    conv = group_of[id(model.backbone.stem[0].conv.weight)]
    norm = group_of[id(model.backbone.stem[0].norm.weight)]
    bias = group_of[id(model.head_one.class_branch[0][-1].bias)]
    assert (conv["muon"], conv["sgd"], conv["weight_decay"], conv["base_lr"]) == (0.4, 0.6, 1e-3, 0.01)
    assert (norm["muon"], norm["sgd"], norm["weight_decay"], norm["is_bias"]) == (0.0, 1.0, 0.0, False)
    assert (bias["muon"], bias["is_bias"], bias["base_lr"]) == (0.0, True, 0.03)
