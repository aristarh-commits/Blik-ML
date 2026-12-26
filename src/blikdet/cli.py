"""Команды: blikdet fetch, split, train, evaluate, predict, learn, inspect, app, info."""

import argparse

import torch
from torch.utils.flop_counter import FlopCounterMode

from .checkpoint import load_detector
from .data import CocoAnnotations
from .evaluate import ValidationSet, detect, inspection, score
from .model import SIZES, Detector
from .predict import predict
from .split import split
from .train import load_data_config, load_recipe, train


def main() -> None:
    parser = argparse.ArgumentParser(prog="blikdet", description="Детектор объектов без NMS")
    commands = parser.add_subparsers(dest="command", required=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    p = commands.add_parser("fetch", help="скачать готовые веса")
    p.add_argument("size", choices=("n", "s", "b4"), help="n, s — D-FINE, обученная на COCO; b4 — основа для learn")
    p.add_argument("output", help="куда сохранить, например weights/dfine-s.pt")

    p = commands.add_parser("split", help="поделить разметку COCO на обучающую и проверочную")
    p.add_argument("annotations")
    p.add_argument("output", help="папка для train.json и val.json")
    p.add_argument("--val", type=float, default=0.2, help="доля проверочных фото")

    p = commands.add_parser("train", help="обучить собственную сеть или дообучить D-FINE")
    p.add_argument("recipe", help="рецепт: configs/coco-s.toml, configs/dfine-s.toml и другие")
    p.add_argument("--data", required=True, help="пути к данным, например configs/data-coco.toml")
    p.add_argument("--output", required=True, help="папка для весов и журнала")
    p.add_argument("--weights", help="начальные веса: best.pt предыдущего этапа")
    p.add_argument("--resume", action="store_true", help="продолжить остановленное обучение")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device")

    p = commands.add_parser("predict", help="распознать фото")
    p.add_argument("weights")
    p.add_argument("source", help="фото или папка")
    p.add_argument("output", help="папка для картинок с рамками и predictions.json")
    p.add_argument("--threshold", type=float, default=0.4, help="минимальная уверенность")
    p.add_argument("--image-size", type=int)
    p.add_argument("--device", default=device)

    p = commands.add_parser("evaluate", help="посчитать mAP")
    p.add_argument("weights")
    p.add_argument("--data", required=True)
    p.add_argument("--mode", choices=("one", "many"), default="one", help="one — без NMS, many — с NMS")
    p.add_argument("--image-size", type=int)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default=device)

    p = commands.add_parser("learn", help="запомнить годные изделия: фото брака не нужны")
    p.add_argument("photos", help="папка, где только годные изделия")
    p.add_argument("output", help="куда сохранить модель")
    p.add_argument("--backbone", default="weights/b4.pth", help="файл от команды fetch b4")
    p.add_argument("--false-alarms", type=float, default=0.03, help="допустимая доля ложных тревог на годных")
    p.add_argument("--image-size", type=int, default=896)
    p.add_argument("--device", default=device)

    p = commands.add_parser("inspect", help="найти отличия от годных изделий")
    p.add_argument("weights", help="модель от команды learn")
    p.add_argument("source", help="фото или папка")
    p.add_argument("output", help="папка для картинок, report.csv и predictions.json")
    p.add_argument("--device", default=device)

    p = commands.add_parser("app", help="открыть программу контроля изделий в браузере")
    p.add_argument("--folder", default="products", help="где хранить снимки и модели")
    p.add_argument("--port", type=int, help="по умолчанию 8765, а если он занят — любой свободный")
    p.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    p.add_argument("--device", default=device)

    commands.add_parser("info", help="параметры и FLOPs всех размеров")
    args = parser.parse_args()

    if args.command == "fetch" and args.size == "b4":
        from .reference import fetch_backbone

        fetch_backbone(args.output)
    elif args.command == "app":
        from .desktop import run

        run(args.folder, args.port, args.device, not args.no_browser)
    elif args.command == "learn":
        from .reference import learn

        learn(args.photos, args.backbone, args.output, args.false_alarms, args.image_size, args.device)
    elif args.command == "inspect":
        from .reference import inspect, load_reference

        model = load_reference(args.weights).to(args.device, memory_format=torch.channels_last)
        inspect(model, args.source, args.output)
    elif args.command == "fetch":
        from .dfine import fetch

        fetch(args.size, args.output)
    elif args.command == "split":
        split(args.annotations, args.output, args.val)
    elif args.command == "predict":
        model, names = load_detector(args.weights, args.image_size)
        model = model.for_deployment().to(args.device, memory_format=torch.channels_last)
        predict(model, names, args.source, args.output, args.threshold)
    elif args.command == "train":
        train(load_recipe(args.recipe), load_data_config(args.data), args.output, args.weights, args.resume,
              args.device, args.workers)  # fmt: skip
    elif args.command == "evaluate":
        model, _ = load_detector(args.weights, args.image_size)
        data = load_data_config(args.data)
        annotations = CocoAnnotations(data.val_annotations, data.val_images)
        dataset = ValidationSet(annotations, model.image_size, model.stretch)
        model = model.for_deployment(args.mode).to(args.device, memory_format=torch.channels_last)
        detections = detect(model, dataset, args.mode, args.batch, args.workers)
        for name, value in score(annotations, detections).items():
            print(f"{name:10} {value}")
        for row in inspection(annotations, detections):
            print(f"порог {row['threshold']:.2f}: поймано {row['caught']:.0%} фото с объектами, "
                  f"ложных тревог {row['false_alarms']:.0%}")  # fmt: skip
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
