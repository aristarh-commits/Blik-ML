"""Программа контроля изделий: страница в браузере, а хранение и расчёты — на этом же компьютере.

Каждое изделие — отдельная папка: product.json (что есть и что решено), photos (снимки) и model.pt (модель).
Наружу программа не отвечает: только своему компьютеру и только своей странице.
"""

import hashlib
import hmac
import io
import json
import re
import secrets
import shutil
import threading
import time
import zipfile
from datetime import datetime
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler
from importlib.resources import files
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, quote, urlsplit

import cv2
import numpy as np

from .desktop import PAGE
from .predict import SUFFIXES, add_photo, new_draft
from .reference import LEAST_PHOTOS, Reference, build, examine, fetch_backbone, load_reference, store, write_report

LARGEST = 60 * 2**20  # байт в одном снимке
SENSITIVITIES = (0.01, 0.03, 0.1)


class Refusal(Exception):
    """Просьбу выполнить нельзя. Текст показывается человеку."""

    def __init__(self, text: str, status: int = 400):
        super().__init__(text)
        self.status = status


def decode(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise Refusal("это не фото или формат не поддерживается: подойдут JPEG, PNG, BMP, WebP и TIFF", 415)
    return image


class Workshop:
    """Изделия, их снимки и модели. Все изменения product.json проходят под одним замком."""

    def __init__(self, folder: str | Path, device: str = "cpu", image_size: int = 896,
                 backbone: str | Path | None = None):  # fmt: skip
        self.folder, self.device, self.image_size = Path(folder), device, image_size
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.backbone = Path(backbone) if backbone else self.folder / "b4.pth"
        self.lock = threading.RLock()
        self.job: dict | None = None  # текущее или последнее обучение
        self.models: dict[str, tuple[str, Reference]] = {}

    # хранение

    def _home(self, product: str) -> Path:
        home = self.folder / product
        if not (home / "product.json").exists():
            raise Refusal("такого изделия нет", 404)
        return home

    def _read(self, product: str) -> dict:
        return json.loads((self._home(product) / "product.json").read_text(encoding="utf-8"))

    def _write(self, product: str, content: dict) -> None:
        path = self.folder / product / "product.json"
        draft = path.with_suffix(".tmp")
        draft.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
        draft.replace(path)

    def _keep(self, product: str, name: str, data: bytes) -> dict:
        """Сохраняет снимок. Имя файла — отпечаток содержимого, поэтому повторы видны сразу."""
        name = re.split(r"[/\\]", name)[-1].strip() or "фото"
        suffix = Path(name).suffix.lower()
        number = hashlib.sha256(data).hexdigest()[:16]
        entry = {"id": number, "name": name, "file": number + (suffix if suffix in SUFFIXES else ".img")}
        path = self._home(product) / "photos" / entry["file"]
        if not path.exists():
            draft = path.with_name(path.name + ".tmp")  # чтобы внезапное закрытие не оставило обрезанный снимок
            draft.write_bytes(data)
            draft.replace(path)
        return entry

    def _tidy(self, product: str, content: dict) -> None:
        """Удаляет снимки, на которые больше никто не ссылается."""
        used = {e["file"] for e in content["good"] + content["checks"]}
        for path in (self.folder / product / "photos").iterdir():
            if path.name not in used:
                path.unlink()

    # изделия

    def products(self) -> list[dict]:
        with self.lock:
            found = [p.parent.name for p in self.folder.glob("*/product.json")]
            brief = [{k: v for k, v in self.product(p).items() if k not in ("good", "checks")} for p in found]
        return sorted(brief, key=lambda p: p["name"].lower())

    def create(self, name: str) -> dict:
        name = " ".join(name.split())[:80]
        if not name:
            raise Refusal("назовите изделие")
        with self.lock:
            if any(p["name"].lower() == name.lower() for p in self.products()):
                raise Refusal(f"изделие «{name}» уже есть", 409)
            product = secrets.token_hex(4)
            (self.folder / product / "photos").mkdir(parents=True)
            self._write(product, {"name": name, "false_alarms": 0.03, "good": [], "checks": [], "learned": None})
            return self.product(product)

    def delete(self, product: str) -> None:
        with self.lock:
            home = self._home(product)
            if self._busy(product):
                raise Refusal("дождитесь конца обучения", 409)
            self.models.pop(product, None)
            shutil.rmtree(home)

    def product(self, product: str) -> dict:
        """Всё об изделии для страницы. stale — годные фото изменились после обучения."""
        with self.lock:
            content = self._read(product)
            learned = content["learned"]
            now = {e["id"] for e in content["good"]}
            stale = bool(learned) and set(learned.pop("photos")) != now
            if learned:
                learned["odd"] = [o for o in learned["odd"] if o["id"] in now]
            job = self.job if self.job and self.job["product"] == product else None
            return {"id": product, **content, "good_count": len(now), "stale": stale, "least": LEAST_PHOTOS,
                    "job": {k: v for k, v in job.items() if k != "product"} if job else None}  # fmt: skip

    # снимки

    def add_good(self, product: str, name: str, data: bytes) -> dict:
        decode(data)
        with self.lock:
            content = self._read(product)
            entry = self._keep(product, name, data)
            if any(e["id"] == entry["id"] for e in content["good"]):
                raise Refusal("такое же фото уже есть среди годных", 409)
            content["good"].append(entry)
            for check in content["checks"]:
                if check["id"] == entry["id"]:
                    check["mark"] = "good"
            self._write(product, content)
        return entry

    def remove_good(self, product: str, photo: str) -> None:
        with self.lock:
            content = self._read(product)
            content["good"] = [e for e in content["good"] if e["id"] != photo]
            for check in content["checks"]:
                if check["id"] == photo and check["mark"] == "good":
                    check["mark"] = None
            self._write(product, content)
            self._tidy(product, content)

    def accept(self, product: str, photo: str) -> None:
        """Человек посмотрел подозрительное фото и считает изделие годным: больше о нём не напоминать."""
        with self.lock:
            content = self._read(product)
            if content["learned"]:
                content["learned"]["odd"] = [o for o in content["learned"]["odd"] if o["id"] != photo]
                self._write(product, content)

    def picture(self, product: str, photo: str, width: int) -> bytes:
        """Снимок в JPEG не шире width: браузеры не показывают TIFF, а полный размер им ни к чему."""
        with self.lock:
            content = self._read(product)
            found = [e for e in content["good"] + content["checks"] if e["id"] == photo]
            if not found:
                raise Refusal("такого фото нет", 404)
            data = (self.folder / product / "photos" / found[0]["file"]).read_bytes()
        image = decode(data)
        scale = min(max(width, 32) / image.shape[1], 1)
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()

    # обучение

    def _busy(self, product: str | None = None) -> bool:
        return bool(self.job) and self.job["state"] == "running" and product in (None, self.job["product"])

    def learn(self, product: str, false_alarms: float) -> None:
        """Запускает обучение в фоне. За ходом следят через поле job у product()."""
        if false_alarms not in SENSITIVITIES:
            raise Refusal("такой строгости нет")
        with self.lock:
            content = self._read(product)
            if self._busy():
                raise Refusal("уже идёт обучение, дождитесь его конца", 409)
            if len(content["good"]) < LEAST_PHOTOS:
                raise Refusal(f"нужно хотя бы {LEAST_PHOTOS} годных фото, сейчас {len(content['good'])}")
            content["false_alarms"] = false_alarms
            self._write(product, content)
            self.job = {"product": product, "state": "running", "stage": "Готовлюсь", "progress": 0.0, "error": None}
        threading.Thread(target=self._learn, args=(product, content["good"], false_alarms), daemon=True).start()

    def _learn(self, product: str, good: list[dict], false_alarms: float) -> None:
        job, started = self.job, time.perf_counter()
        try:
            if not self.backbone.exists():
                job["stage"] = "Скачиваю основу, 54 МБ — только в первый раз"
                fetch_backbone(self.backbone)
            job["stage"] = "Запоминаю годные изделия"
            photos = self.folder / product / "photos"
            model, odd = build([photos / e["file"] for e in good], self.backbone, false_alarms, self.image_size, self.device,
                               lambda share: job.update(progress=round(0.9 * share, 3)))  # fmt: skip
            store(model, self.folder / product / "model.pt")
            number = {e["file"]: e["id"] for e in good}
            version = secrets.token_hex(4)
            learned = {
                "version": version, "photos": sorted(number.values()), "count": len(good), "false_alarms": false_alarms,
                "when": datetime.now().isoformat(timespec="seconds"), "seconds": round(time.perf_counter() - started),
                "odd": [{"id": number[p.name], "deviation": round(value, 3)} for value, p in odd],
            }  # fmt: skip
            with self.lock:
                self.models[product] = (version, model)
                content = self._read(product)
                content["learned"] = learned
                self._write(product, content)
            self._recheck(product, model, job)
            job.update(state="done", progress=1.0)
        except Exception as error:  # поток не должен умереть молча: ошибку увидит человек
            job.update(state="failed", error=str(error) or type(error).__name__)

    def _recheck(self, product: str, model: Reference, job: dict) -> None:
        """Новая модель заново оценивает уже проверенные фото, кроме тех, что сама запомнила."""
        job["stage"] = "Перепроверяю прежние фото"
        content = self._read(product)
        known = {e["id"] for e in content["good"]}
        waiting = [c for c in content["checks"] if c["id"] not in known]
        for k, check in enumerate(waiting):
            path = self.folder / product / "photos" / check["file"]
            if path.exists():
                self._save_check(product, {**check, **self._judge(model, decode(path.read_bytes()))}, only_existing=True)
            job["progress"] = round(0.9 + 0.1 * (k + 1) / len(waiting), 3)

    # проверка

    def _model(self, product: str) -> Reference:
        with self.lock:
            learned = self._read(product)["learned"]
            if not learned:
                raise Refusal("сначала обучите модель на годных фото", 409)
            kept = self.models.get(product)
            if not kept or kept[0] != learned["version"]:
                model = load_reference(self.folder / product / "model.pt").to(self.device)
                kept = self.models[product] = (learned["version"], model)
            return kept[1]

    @staticmethod
    def _judge(model: Reference, image: np.ndarray) -> dict:
        excess, found = examine(model, image)
        height, width = image.shape[:2]
        boxes = [[round(v, 4) for v in (x1 / width, y1 / height, (x2 - x1) / width, (y2 - y1) / height)]
                 for x1, y1, x2, y2 in found[:, :4].tolist()]  # fmt: skip
        return {"deviation": round(excess, 3), "reject": excess > 1, "boxes": boxes}

    def _save_check(self, product: str, check: dict, only_existing: bool = False) -> dict:
        with self.lock:
            content = self._read(product)
            place = next((k for k, c in enumerate(content["checks"]) if c["id"] == check["id"]), None)
            if place is None:
                if only_existing:
                    return check
                content["checks"].append(check)
            else:
                check["mark"] = content["checks"][place]["mark"]
                content["checks"][place] = check
            self._write(product, content)
        return check

    def check(self, product: str, name: str, data: bytes) -> dict:
        image = decode(data)
        model = self._model(product)
        with self.lock:
            if hashlib.sha256(data).hexdigest()[:16] in {e["id"] for e in self._read(product)["good"]}:
                raise Refusal("это фото уже среди годных: модель его помнит, проверка ничего не покажет", 409)
        result = self._judge(model, image)
        with self.lock:
            entry = self._keep(product, name, data)
            when = datetime.now().isoformat(timespec="seconds")
            return self._save_check(product, {**entry, "when": when, "mark": None, **result})

    def mark(self, product: str, photo: str, verdict: str | None) -> None:
        """Слово человека: good — изделие годное (фото уходит в обучение), bad — брак, None — отменить."""
        if verdict not in ("good", "bad", None):
            raise Refusal("неизвестная отметка")
        with self.lock:
            content = self._read(product)
            check = next((c for c in content["checks"] if c["id"] == photo), None)
            if check is None:
                raise Refusal("такого фото нет", 404)
            check["mark"] = verdict
            content["good"] = [e for e in content["good"] if e["id"] != photo]
            if verdict == "good":
                content["good"].append({k: check[k] for k in ("id", "name", "file")})
            self._write(product, content)

    def clear_checks(self, product: str) -> None:
        with self.lock:
            content = self._read(product)
            content["checks"] = []
            self._write(product, content)
            self._tidy(product, content)

    # выгрузка

    def report(self, product: str) -> bytes:
        words = {"good": "годное", "bad": "брак", None: ""}
        rows = [{"фото": c["name"], "решение модели": "брак" if c["reject"] else "годное", "отклонение": c["deviation"],
                 "решение человека": words[c["mark"]], "проверено": c["when"].replace("T", " ")}
                for c in self._read(product)["checks"]]  # fmt: skip
        if not rows:
            raise Refusal("проверенных фото пока нет", 404)
        text = io.StringIO(newline="")
        write_report(text, rows)
        return text.getvalue().encode("utf-8-sig")

    def defects(self, product: str) -> bytes:
        """Архив подтверждённого брака с черновиком разметки COCO: пригодится, чтобы обучить модель дефектов."""
        found = [c for c in self._read(product)["checks"] if c["mark"] == "bad"]
        if not found:
            raise Refusal("подтверждённого брака пока нет: отметьте его кнопкой «Это брак»", 404)
        draft, packed, taken = new_draft(["дефект"]), io.BytesIO(), set()
        with zipfile.ZipFile(packed, "w") as archive:
            for check in found:
                name = check["name"]
                if name.lower() in taken:
                    name = f"{Path(name).stem}-{check['id'][:6]}{Path(name).suffix}"
                taken.add(name.lower())
                data = (self._home(product) / "photos" / check["file"]).read_bytes()
                image = decode(data)
                height, width = image.shape[:2]
                table = [(x * width, y * height, (x + w) * width, (y + h) * height, check["deviation"], 0)
                         for x, y, w, h in check["boxes"]]  # fmt: skip
                add_photo(draft, name, image, np.array(table).reshape(-1, 6))
                archive.writestr(f"images/{name}", data)
            archive.writestr("annotations.json", json.dumps(draft, ensure_ascii=False, indent=1))
        return packed.getvalue()


class Handler(BaseHTTPRequestHandler):
    server_version = "blikdet"
    protocol_version = "HTTP/1.1"
    workshop: Workshop
    key: str

    def do_GET(self) -> None:
        self._serve("GET")

    def do_POST(self) -> None:
        self._serve("POST")

    def do_DELETE(self) -> None:
        self._serve("DELETE")

    def log_message(self, *_) -> None:
        pass

    def _serve(self, method: str) -> None:
        self.unread, self.entering = int(self.headers.get("Content-Length") or 0), False
        try:
            self._guard(method)
            address = urlsplit(self.path)
            query = {k: v[-1] for k, v in parse_qs(address.query).items()}
            self._route(method, PurePosixPath(address.path).parts[1:], query)
        except Refusal as refusal:
            if method == "GET" and urlsplit(self.path).path == "/":
                page = PAGE.format(title="Программа вас не узнала", text=str(refusal), refresh="")
                return self._send(page.encode(), "text/html; charset=utf-8", status=refusal.status)
            self._json({"error": str(refusal)}, refusal.status)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as error:
            self._json({"error": f"внутренняя ошибка: {error}"}, 500)

    def _guard(self, method: str) -> None:
        """Программой управляет только её страница: не чужой сайт и не другой пользователь этого компьютера."""
        port = self.server.server_address[1]
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            raise Refusal("неизвестный адрес", 403)
        # такой заголовок чужая страница без разрешения сервера послать не может
        if method != "GET" and self.headers.get("X-Blikdet") != "1":
            raise Refusal("запрос не со страницы программы", 403)
        # ключ приходит в адресе при открытии программы, дальше браузер хранит его сам
        self.entering = hmac.compare_digest(parse_qs(urlsplit(self.path).query).get("key", [""])[-1].encode(), self.key.encode())
        cookies = SimpleCookie(self.headers.get("Cookie") or "")
        known = cookies[self._cookie].value if self._cookie in cookies else ""
        if not self.entering and not hmac.compare_digest(known.encode(), self.key.encode()):
            raise Refusal("откройте программу её значком: так она узнает вас", 403)

    @property
    def _cookie(self) -> str:
        return f"blikdet-{self.server.server_address[1]}"

    def _route(self, method: str, parts: tuple[str, ...], query: dict[str, str]) -> None:
        w = self.workshop
        if method == "GET" and not parts:
            page = files("blikdet").joinpath("app.html").read_bytes()
            return self._send(page, "text/html; charset=utf-8")
        if (method, *parts) == ("POST", "api", "quit"):
            self._json(None)
            return threading.Thread(target=self.server.shutdown).start()
        if parts[:2] != ("api", "products"):
            raise Refusal("такой страницы нет", 404)
        parts = parts[2:]
        if any(not re.fullmatch(r"[0-9a-f]{8,16}", p) for p in parts[::2]):
            raise Refusal("такого адреса нет", 404)
        match (method, *parts):
            case ("GET",):
                self._json(w.products())
            case ("POST",):
                self._json(w.create(str(self._fields().get("name", ""))))
            case ("GET", p):
                self._json(w.product(p))
            case ("DELETE", p):
                self._json(w.delete(p))
            case ("POST", p, "good"):
                self._json(w.add_good(p, query.get("name", ""), self._body()))
            case ("DELETE", p, "good", photo):
                self._json(w.remove_good(p, photo))
            case ("POST", p, "good", photo):
                self._json(w.accept(p, photo))
            case ("GET", p, "photos", photo):
                width = query.get("w", "320")
                self._send(w.picture(p, photo, int(width) if width.isdecimal() else 320), "image/jpeg", keep=True)
            case ("POST", p, "learn"):
                self._json(w.learn(p, self._fields().get("false_alarms")))
            case ("POST", p, "checks"):
                self._json(w.check(p, query.get("name", ""), self._body()))
            case ("DELETE", p, "checks"):
                self._json(w.clear_checks(p))
            case ("POST", p, "checks", photo):
                self._json(w.mark(p, photo, self._fields().get("mark")))
            case ("GET", p, "report"):
                self._send(w.report(p), "text/csv; charset=utf-8", f"{w.product(p)['name']} — отчёт.csv")
            case ("GET", p, "defects"):
                self._send(w.defects(p), "application/zip", f"{w.product(p)['name']} — брак.zip")
            case _:
                raise Refusal("такого адреса нет", 404)

    def _body(self) -> bytes:
        if self.unread > LARGEST:
            raise Refusal(f"фото больше {LARGEST // 2**20} МБ", 413)
        data = self.rfile.read(self.unread)
        self.unread = 0
        return data

    def _fields(self) -> dict:
        try:
            fields = json.loads(self._body() or b"{}")
        except ValueError:
            fields = None
        if not isinstance(fields, dict):
            raise Refusal("непонятный запрос")
        return fields

    def _json(self, content, status: int = 200) -> None:
        self._send(json.dumps(content, ensure_ascii=False).encode(), "application/json; charset=utf-8", status=status)

    def _send(self, data: bytes, kind: str, download: str = "", keep: bool = False, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "private, max-age=31536000, immutable" if keep else "no-store")
        if self.entering:  # со Strict вместо Lax Firefox не посылает ключ при обновлении страницы, открытой из файла
            self.send_header("Set-Cookie", f"{self._cookie}={self.key}; Path=/; HttpOnly; SameSite=Lax")
        if download:
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(download)}")
        if self.unread:  # тело не прочитано: следующий запрос по этому соединению был бы испорчен
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(data)


def handler(workshop: Workshop, key: str) -> type[Handler]:
    return type("Handler", (Handler,), {"workshop": workshop, "key": key})
