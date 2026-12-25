"""Команды: blikdet train, blikdet evaluate, blikdet info."""

import argparse

import torch
from torch.utils.flop_counter import FlopCounterMode

from .data import CocoAnnotations
from .evaluate import ValidationSet, evaluate
from .model import SIZES, Detector
from .train import load_data_config, load_detector, load_recipe, train


def main() -> None:
    parser = argparse.ArgumentParser(prog="blikdet", description="Детектор объектов без NMS")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("train", help="обучить модель")
    p.add_argument("recipe", help="рецепт, например configs/coco-s.toml")
    p.add_argument("--data", required=True, help="пути к данным, например configs/data-coco.toml")
    p.add_argument("--output", required=True, help="папка для весов и журнала")
    p.add_argument("--weights", help="начальные веса: best.pt предыдущего этапа")
    p.add_argument("--resume", action="store_true", help="продолжить остановленное обучение")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device")

    p = commands.add_parser("evaluate", help="посчитать mAP")
    p.add_argument("weights")
    p.add_argument("--data", required=True)
    p.add_argument("--mode", choices=("one", "many"), default="one", help="one — без NMS, many — с NMS")
    p.add_argument("--image-size", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    commands.add_parser("info", help="параметры и FLOPs всех размеров")
    args = parser.parse_args()

    if args.command == "train":
        train(load_recipe(args.recipe), load_data_config(args.data), args.output, args.weights, args.resume,
              args.device, args.workers)  # fmt: skip
    elif args.command == "evaluate":
        model, _ = load_detector(args.weights)
        data = load_data_config(args.data)
        dataset = ValidationSet(CocoAnnotations(data.val_annotations, data.val_images), args.image_size)
        model = model.for_deployment(args.mode).to(args.device, memory_format=torch.channels_last)
        for name, value in evaluate(model, dataset, args.mode, args.batch, args.workers).items():
            print(f"{name:10} {value}")
    else:
        for size in SIZES:
            parameters, flops = complexity(size)
            print(f"{size}: {parameters / 1e6:.1f} млн параметров, {flops / 1e9:.1f} млрд FLOPs")


def complexity(size: str, image_size: int = 640) -> tuple[int, int]:
    """Параметры и FLOPs рабочей модели с одной головой."""
    model = Detector(size).for_deployment()
    with FlopCounterMode(display=False) as counter, torch.no_grad():
        model(torch.zeros(1, 3, image_size, image_size))
    return sum(p.numel() for p in model.parameters()), counter.get_total_flops()


if __name__ == "__main__":
    main()
