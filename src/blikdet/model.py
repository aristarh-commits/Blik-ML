"""Архитектура детектора: свёрточная основа, шея FPN+PAN и две головы.

Голова «один ко многим» помогает учиться, голова «один к одному» выдаёт рамки без NMS.
Устройство и целевые показатели описаны в docs/yolo26-study.md.
"""

import copy
import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from .boxes import distances_to_boxes

STRIDES = (8, 16, 32)
Mode = Literal["one", "many"]


@dataclass(frozen=True)
class Size:
    depth: float
    width: float
    max_channels: int
    nested: bool  # вложенные CSP-блоки и на ранних стадиях основы

    def channels(self, base: int) -> int:
        return math.ceil(min(base, self.max_channels) * self.width / 8) * 8

    def repeats(self, base: int) -> int:
        return max(round(base * self.depth), 1)


SIZES = {
    "n": Size(0.50, 0.25, 1024, False),
    "s": Size(0.50, 0.50, 1024, False),
    "m": Size(0.50, 1.00, 512, True),
    "l": Size(1.00, 1.00, 512, True),
    "x": Size(1.00, 1.50, 512, True),
}


class Prediction(NamedTuple):
    """Сырой выход одной головы. A — число точек на всех масштабах."""

    distances: Tensor  # (B, A, 4), до сторон рамки, в шагах сетки
    logits: Tensor  # (B, A, C)
    points: Tensor  # (A, 2), пиксели
    strides: Tensor  # (A, 1)

    def boxes(self) -> Tensor:
        return distances_to_boxes(self.points, self.distances.float() * self.strides)


class ConvUnit(nn.Module):
    """Свёртка, нормализация, SiLU."""

    def __init__(self, inputs: int, outputs: int, kernel: int = 1, stride: int = 1, groups: int = 1, act: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, groups=groups, bias=False)
        self.norm = nn.BatchNorm2d(outputs, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.norm(self.conv(x)))

    def fold(self) -> None:
        """Вливает нормализацию в свёртку: выход тот же, работы меньше."""
        if isinstance(self.norm, nn.BatchNorm2d):
            self.conv = fuse_conv_bn_eval(self.conv, self.norm)
            self.norm = nn.Identity()


class Residual(nn.Module):
    """Две свёртки 3x3 с обходной связью."""

    def __init__(self, channels: int, squeeze: float):
        super().__init__()
        hidden = int(channels * squeeze)
        self.body = nn.Sequential(ConvUnit(channels, hidden, 3), ConvUnit(hidden, channels, 3))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


class NestedCSP(nn.Module):
    """Малый CSP-блок: одна половина каналов идёт через два Residual, вторая напрямую."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = channels // 2
        self.main = ConvUnit(channels, hidden)
        self.side = ConvUnit(channels, hidden)
        self.merge = ConvUnit(2 * hidden, channels)
        self.body = nn.Sequential(Residual(hidden, 1.0), Residual(hidden, 1.0))

    def forward(self, x: Tensor) -> Tensor:
        return self.merge(torch.cat((self.body(self.main(x)), self.side(x)), 1))


class SelfAttention(nn.Module):
    """Самовнимание по всей карте признаков; положение кодирует свёртка по каналам."""

    def __init__(self, channels: int):
        super().__init__()
        self.heads = max(channels // 64, 1)
        self.value_dim = channels // self.heads
        self.key_dim = self.value_dim // 2
        self.split = (self.key_dim, self.key_dim, self.value_dim)
        self.project_in = ConvUnit(channels, self.heads * sum(self.split), act=False)
        self.project_out = ConvUnit(channels, channels, act=False)
        self.position = ConvUnit(channels, channels, 3, groups=channels, act=False)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        query, key, value = self.project_in(x).view(b, self.heads, -1, h * w).split(self.split, 2)
        weights = (query.transpose(-2, -1) @ key * self.key_dim**-0.5).softmax(-1)
        mixed = (value @ weights.transpose(-2, -1)).view(b, c, h, w)
        return self.project_out(mixed + self.position(value.reshape(b, c, h, w)))


class AttentionBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.attention = SelfAttention(channels)
        self.mlp = nn.Sequential(ConvUnit(channels, 2 * channels), ConvUnit(2 * channels, channels, act=False))

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(x)
        return x + self.mlp(x)


class CSPStage(nn.Module):
    """Основной блок сети: выход каждого внутреннего блока попадает в общую склейку."""

    def __init__(
        self,
        inputs: int,
        outputs: int,
        repeats: int,
        kind: Literal["plain", "nested", "attention"],
        expansion: float = 0.5,
    ):
        super().__init__()
        self.hidden = int(outputs * expansion)
        build = {
            "plain": lambda c: Residual(c, 0.5),
            "nested": NestedCSP,
            "attention": lambda c: nn.Sequential(Residual(c, 0.5), AttentionBlock(c)),
        }[kind]
        self.split = ConvUnit(inputs, 2 * self.hidden)
        self.merge = ConvUnit((2 + repeats) * self.hidden, outputs)
        self.blocks = nn.ModuleList(build(self.hidden) for _ in range(repeats))

    def forward(self, x: Tensor) -> Tensor:
        parts = list(self.split(x).chunk(2, 1))
        for block in self.blocks:
            parts.append(block(parts[-1]))
        return self.merge(torch.cat(parts, 1))


class PyramidPooling(nn.Module):
    """Три max-pool подряд: точка видит окрестности 5, 9 и 13."""

    def __init__(self, channels: int):
        super().__init__()
        self.reduce = ConvUnit(channels, channels // 2, act=False)
        self.merge = ConvUnit(channels // 2 * 4, channels)
        self.pool = nn.MaxPool2d(5, 1, 2)

    def forward(self, x: Tensor) -> Tensor:
        parts = [self.reduce(x)]
        for _ in range(3):
            parts.append(self.pool(parts[-1]))
        return x + self.merge(torch.cat(parts, 1))


class SplitAttention(nn.Module):
    """Внимание на половине каналов, вторая половина проходит без изменений."""

    def __init__(self, channels: int, repeats: int):
        super().__init__()
        self.split = ConvUnit(channels, channels)
        self.merge = ConvUnit(channels, channels)
        self.blocks = nn.Sequential(*(AttentionBlock(channels // 2) for _ in range(repeats)))

    def forward(self, x: Tensor) -> Tensor:
        kept, mixed = self.split(x).chunk(2, 1)
        return self.merge(torch.cat((kept, self.blocks(mixed)), 1))


class Backbone(nn.Module):
    def __init__(self, size: Size):
        super().__init__()
        c1, c2, c3, c4, c5 = (size.channels(c) for c in (64, 128, 256, 512, 1024))
        n = size.repeats(2)
        early = "nested" if size.nested else "plain"
        self.stem = nn.Sequential(ConvUnit(3, c1, 3, 2), ConvUnit(c1, c2, 3, 2), CSPStage(c2, c3, n, early, 0.25))
        self.stage3 = nn.Sequential(ConvUnit(c3, c3, 3, 2), CSPStage(c3, c4, n, early, 0.25))
        self.stage4 = nn.Sequential(ConvUnit(c4, c4, 3, 2), CSPStage(c4, c4, n, "nested"))
        self.stage5 = nn.Sequential(
            ConvUnit(c4, c5, 3, 2), CSPStage(c5, c5, n, "nested"), PyramidPooling(c5), SplitAttention(c5, n)
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        fine = self.stage3(self.stem(x))
        middle = self.stage4(fine)
        return fine, middle, self.stage5(middle)


class Neck(nn.Module):
    """Обмен признаками между масштабами: сначала сверху вниз, затем обратно."""

    def __init__(self, size: Size):
        super().__init__()
        c3, c4, c5 = (size.channels(c) for c in (256, 512, 1024))
        n = size.repeats(2)
        self.up = nn.Upsample(scale_factor=2)
        self.down_to_middle = CSPStage(c5 + c4, c4, n, "nested")
        self.down_to_fine = CSPStage(c4 + c4, c3, n, "nested")
        self.shrink_fine = ConvUnit(c3, c3, 3, 2)
        self.up_to_middle = CSPStage(c3 + c4, c4, n, "nested")
        self.shrink_middle = ConvUnit(c4, c4, 3, 2)
        self.up_to_coarse = CSPStage(c4 + c5, c5, 1, "attention")

    def forward(self, features: tuple[Tensor, Tensor, Tensor]) -> list[Tensor]:
        fine, middle, coarse = features
        mixed = self.down_to_middle(torch.cat((self.up(coarse), middle), 1))
        fine = self.down_to_fine(torch.cat((self.up(mixed), fine), 1))
        middle = self.up_to_middle(torch.cat((self.shrink_fine(fine), mixed), 1))
        coarse = self.up_to_coarse(torch.cat((self.shrink_middle(middle), coarse), 1))
        return [fine, middle, coarse]


class Head(nn.Module):
    """Раздельные ветви рамок и классов на каждом масштабе."""

    def __init__(self, inputs: list[int], num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        box = max(16, inputs[0] // 4)
        cls = max(inputs[0], min(num_classes, 100))
        self.box_branch = nn.ModuleList(
            nn.Sequential(ConvUnit(c, box, 3), ConvUnit(box, box, 3), nn.Conv2d(box, 4, 1)) for c in inputs
        )
        self.class_branch = nn.ModuleList(
            nn.Sequential(
                ConvUnit(c, c, 3, groups=c),
                ConvUnit(c, cls),
                ConvUnit(cls, cls, 3, groups=cls),
                ConvUnit(cls, cls),
                nn.Conv2d(cls, num_classes, 1),
            )
            for c in inputs
        )
        for stride, box_layers, class_layers in zip(STRIDES, self.box_branch, self.class_branch):
            nn.init.constant_(box_layers[-1].bias, 2.0)
            # на старте ждём около пяти объектов на кадр 640x640
            nn.init.constant_(class_layers[-1].bias, math.log(5 / num_classes / (640 / stride) ** 2))

    def forward(self, features: list[Tensor]) -> tuple[Tensor, Tensor]:
        distances = [branch(x).flatten(2) for branch, x in zip(self.box_branch, features)]
        logits = [branch(x).flatten(2) for branch, x in zip(self.class_branch, features)]
        return torch.cat(distances, 2).transpose(1, 2), torch.cat(logits, 2).transpose(1, 2)


def grid(features: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Центры ячеек всех масштабов в пикселях и шаг каждой ячейки."""
    points, strides = [], []
    for stride, feature in zip(STRIDES, features):
        h, w = feature.shape[-2:]
        y, x = torch.meshgrid(
            torch.arange(h, device=feature.device, dtype=torch.float32),
            torch.arange(w, device=feature.device, dtype=torch.float32),
            indexing="ij",
        )
        points.append((torch.stack((x, y), -1).view(-1, 2) + 0.5) * stride)
        strides.append(points[-1].new_full((h * w, 1), stride))
    return torch.cat(points), torch.cat(strides)


class Detector(nn.Module):
    stretch = False  # пропорции изображения сохраняются
    image_size = 640

    def __init__(self, size: str = "s", num_classes: int = 80):
        super().__init__()
        self.size, self.num_classes = size, num_classes
        spec = SIZES[size]
        self.backbone = Backbone(spec)
        self.neck = Neck(spec)
        self.head_many = Head([spec.channels(c) for c in (256, 512, 1024)], num_classes)
        self.head_one = copy.deepcopy(self.head_many)

    def forward(self, images: Tensor, mode: Mode = "one") -> Prediction | dict[str, Prediction]:
        """При обучении возвращает выход обеих голов, иначе только выбранной."""
        features = self.neck(self.backbone(images))
        points, strides = grid(features)
        if self.training:
            # градиент «один к одному» не идёт в основу: её учит только голова «один ко многим»
            detached = [f.detach() for f in features]
            return {
                "many": Prediction(*self.head_many(features), points, strides),
                "one": Prediction(*self.head_one(detached), points, strides),
            }
        head = getattr(self, f"head_{mode}")
        if head is None:
            raise ValueError(f"голова «{mode}» удалена при подготовке к работе")
        return Prediction(*head(features), points, strides)

    def for_deployment(self, mode: Mode = "one") -> "Detector":
        """Копия для работы: одна голова, нормализация влита в свёртки."""
        model = copy.deepcopy(self).eval()
        setattr(model, "head_many" if mode == "one" else "head_one", None)
        for module in model.modules():
            if isinstance(module, ConvUnit):
                module.fold()
        return model.requires_grad_(False)
