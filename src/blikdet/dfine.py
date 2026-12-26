"""D-FINE (arXiv:2410.13842) — временная основа, пока нет GPU для обучения собственной сети.

Сеть и функция потерь — код авторов из third_party/dfine (Apache 2.0), здесь только сборка и дообучение.
Готовые веса берутся те, что обучены на COCO: веса с Objects365 авторы не считают разрешёнными для коммерции.
"""

import math
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor, nn

from .checkpoint import load_matching, save
from .data import AugmentConfig
from .third_party.dfine.dfine import DFINE
from .third_party.dfine.dfine_criterion import DFINECriterion
from .third_party.dfine.dfine_decoder import DFINETransformer
from .third_party.dfine.hgnetv2 import HGNetv2
from .third_party.dfine.hybrid_encoder import HybridEncoder
from .third_party.dfine.matcher import HungarianMatcher

URL = "https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_{}_coco.pth"
SHA256 = {
    "n": "41973938d2784d38a9836990d805b8392855ebf611aba55f0f7add90e110744c",
    "s": "48a6c8cc43eb57186843f752e2e8461ddd3326e0d3c575e71e6e960844683e89",
}
COCO_NAMES = (
    "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter "
    "bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee "
    "skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass "
    "cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch "
    "potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink "
    "refrigerator book clock vase scissors teddy_bear hair_drier toothbrush"
).split()


@dataclass(frozen=True)
class Layout:
    stages: tuple[int, ...]  # с каких ступеней основы берутся признаки
    channels: tuple[int, ...]
    strides: tuple[int, ...]
    width: int
    feedforward: int
    expansion: float
    depth: float
    points: tuple[int, ...]


QUERIES = 300  # столько рамок сеть предлагает на каждое фото

SIZES = {
    "n": Layout((2, 3), (512, 1024), (16, 32), 128, 512, 0.34, 0.5, (6, 6)),
    "s": Layout((1, 2, 3), (256, 512, 1024), (8, 16, 32), 256, 1024, 0.5, 0.34, (3, 6, 3)),
}


class DFine(nn.Module):
    """При обучении возвращает сырые выходы для функции потерь, иначе — готовые рамки в пикселях входа."""

    stretch = True  # изображение растягивается до квадрата, как при обучении у авторов

    def __init__(self, size: str, classes: int = 80, image_size: int = 640):
        super().__init__()
        s = SIZES[size]
        points = sum((image_size // stride) ** 2 for stride in s.strides)
        if image_size % 32 or points < QUERIES:
            raise ValueError(f"размер входа {image_size} не подходит: нужен кратный 32 и не меньше 256")
        levels, square = len(s.channels), [image_size, image_size]
        backbone = HGNetv2("B0", use_lab=True, return_idx=list(s.stages), freeze_at=-1, freeze_norm=False,
                           pretrained=False)  # fmt: skip
        encoder = HybridEncoder(
            in_channels=list(s.channels), feat_strides=list(s.strides), hidden_dim=s.width,
            dim_feedforward=s.feedforward, use_encoder_idx=[levels - 1], expansion=s.expansion, depth_mult=s.depth,
            eval_spatial_size=square,
        )  # fmt: skip
        decoder = DFINETransformer(
            num_classes=classes, hidden_dim=s.width, feat_channels=[s.width] * levels, feat_strides=list(s.strides),
            num_levels=levels, num_points=list(s.points), num_layers=3, dim_feedforward=s.feedforward,
            eval_spatial_size=square,
        )  # fmt: skip
        for name in ("anchors", "valid_mask"):  # зависят только от размера входа, в файле весов не нужны
            value = getattr(decoder, name)
            delattr(decoder, name)
            decoder.register_buffer(name, value, persistent=False)
        self.size, self.image_size = size, image_size
        self.network = DFINE(backbone, encoder, decoder)

    def forward(self, images: Tensor, targets: list[dict[str, Tensor]] | None = None):
        output = self.network(images, targets)
        return output if self.training else select_top(output, images.shape[-2:])

    def for_deployment(self, mode: str = "one") -> "DFine":
        """Копия без частей, нужных только при обучении."""
        if mode != "one":
            raise ValueError("у D-FINE одна голова, ей не нужен NMS: уберите режим many")
        copy = deepcopy(self).eval().requires_grad_(False)
        copy.network.deploy()
        return copy


def select_top(output: dict[str, Tensor], shape: tuple[int, int], limit: int = QUERIES) -> list[Tensor]:
    """Самые уверенные пары «рамка — класс». Строка — x1, y1, x2, y2, оценка, класс."""
    scores = output["pred_logits"].float().sigmoid()
    best, flat = scores.flatten(1).topk(min(limit, scores[0].numel()))
    row, label = flat // scores.shape[-1], flat % scores.shape[-1]
    center, side = output["pred_boxes"].float().gather(1, row[..., None].expand(-1, -1, 4)).chunk(2, -1)
    boxes = torch.cat((center - side / 2, center + side / 2), -1) * best.new_tensor(shape[::-1]).repeat(2)
    return list(torch.cat((boxes, best[..., None], label[..., None]), -1))


@dataclass(frozen=True)
class FineTune:
    """Рецепт дообучения на своих данных. Рассчитан на небольшой набор и процессор."""

    size: str
    epochs: int = 30
    batch: int = 8
    image_size: int = 640
    learning_rate: float = 4e-4  # как у авторов для s; у n вдвое больше
    backbone_lr_scale: float = 0.5
    class_lr_scale: float = 10.0  # классификаторы новых классов учатся почти с нуля, им нужна скорость выше
    final_fraction: float = 0.05  # во сколько раз скорость падает к концу, по косинусу
    weight_decay: float = 1e-4
    warmup_epochs: float = 1.0
    plain_epochs: int = 5  # последние эпохи без склейки изображений
    evaluate_every: int = 1
    seed: int = 0
    augment: AugmentConfig = field(default_factory=lambda: AugmentConfig(mosaic=0.5, scale=0.3))

    def learner(self, classes: int) -> "DFineLearner":
        return DFineLearner(self, classes)


class DFineLearner:
    kind = "dfine"
    accumulate = 1
    gradient_limit = 0.1  # как у авторов

    def __init__(self, recipe: FineTune, classes: int):
        self.recipe = recipe
        self.model = DFine(recipe.size, classes, recipe.image_size)
        self.criterion = DFINECriterion(
            HungarianMatcher({"cost_class": 2, "cost_bbox": 5, "cost_giou": 2}, use_focal_loss=True),
            weight_dict={"loss_vfl": 1, "loss_bbox": 5, "loss_giou": 2, "loss_fgl": 0.15, "loss_ddf": 1.5},
            losses=["vfl", "boxes", "local"],
            alpha=0.75,
            num_classes=classes,
        )

    @torch.no_grad()
    def load(self, path: str | Path) -> list[str]:
        """Новые классы начинают со среднего по прежним, то есть с признаков «здесь какой-то объект».

        Со случайного начала сеть долго не отличает объекты от фона, хотя рамки ставит верно.
        """
        missing = load_matching(self.model, path)
        saved = torch.load(path, map_location="cpu", weights_only=True)["model"]
        own = self.model.state_dict()
        for name in missing:
            if "_score_head" in name and name in saved:
                own[name].copy_(saved[name].mean(0, keepdim=True).expand_as(own[name]))
        return missing

    def optimizer(self) -> torch.optim.Optimizer:
        """Готовая основа меняется медленнее, классификаторы быстрее; нормировки и сдвиги не затухают."""
        r, groups = self.recipe, defaultdict(list)
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                backbone, head = "backbone." in name, "_score_head" in name
                groups[r.backbone_lr_scale if backbone else r.class_lr_scale if head else 1.0, p.ndim > 1].append(p)
        return torch.optim.AdamW(
            [{"params": params, "base_lr": r.learning_rate * scale, "weight_decay": r.weight_decay if decays else 0.0}
             for (scale, decays), params in groups.items()],
            lr=r.learning_rate,
        )  # fmt: skip

    def start_epoch(self, epoch: int) -> None:
        pass

    def set_rates(self, optimizer: torch.optim.Optimizer, epoch: int, step: int, warmup_steps: int) -> None:
        low = self.recipe.final_fraction
        decay = low + (1 - low) * (1 + math.cos(math.pi * epoch / self.recipe.epochs)) / 2
        ready = min((step + 1) / warmup_steps, 1.0) if warmup_steps else 1.0
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * decay * ready

    def loss(self, images: Tensor, table: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """table — строки (номер изображения, класс, x1, y1, x2, y2) в пикселях."""
        scale = table.new_tensor(images.shape[:1:-1]).repeat(2)
        low, high = (table[:, 2:] / scale).chunk(2, 1)
        boxes = torch.cat(((low + high) / 2, high - low), 1)
        targets = []
        for k in range(len(images)):
            mine = table[:, 0] == k
            targets.append({"labels": table[mine, 1].long(), "boxes": boxes[mine]})
        parts = defaultdict(float)
        for name, value in self.criterion(self.model(images, targets), targets).items():
            parts[name.split("_")[1]] += value  # одинаковые слагаемые всех слоёв складываются
        return sum(parts.values()), {k: v.detach() for k, v in parts.items()}


def fetch(size: str, path: str | Path) -> None:
    """Скачивает веса авторов, обученные на COCO, и сохраняет их в формате blikdet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    download = path.with_suffix(".download")
    torch.hub.download_url_to_file(URL.format(size), str(download), hash_prefix=SHA256[size])
    convert(size, download, path)
    download.unlink()


def convert(size: str, official: str | Path, path: str | Path) -> None:
    weights = torch.load(official, map_location="cpu", weights_only=True)["model"]
    model = DFine(size)
    # сетка для 640 px строится заново, остальное обязано совпасть полностью
    model.network.load_state_dict({k: v for k, v in weights.items() if k not in ("decoder.anchors", "decoder.valid_mask")})
    save({"kind": "dfine", "size": size, "names": [n.replace("_", " ") for n in COCO_NAMES],
          "image_size": 640, "model": model.state_dict()}, Path(path))  # fmt: skip
