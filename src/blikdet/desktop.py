"""Запуск программы контроля изделий значком или командой: одна копия на папку, страница открывается сразу.

Тяжёлые библиотеки загружаются уже после открытия страницы: браузер ждёт ответа, и человек видит, что запуск идёт.
"""

import argparse
import html
import json
import os
import re
import secrets
import shutil
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows: от второй копии там защищает занятый порт
    fcntl = None

PORT = 8765
PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8"><title>Контроль изделий</title>{refresh}
<body style="font:16px/1.5 system-ui,sans-serif;max-width:560px;margin:15vh auto;padding:0 20px">
<h1 style="font-size:24px">{title}</h1><p>{text}</p></body></html>"""


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64
    # Windows с этим флагом пустила бы на тот же порт вторую копию программы, и они портили бы данные друг друга
    allow_reuse_address = os.name != "nt"


def show(folder: Path, title: str, text: str, address: str = "") -> bool:
    """Открывает страницу через личный файл: ключ в командной строке браузера увидели бы другие пользователи."""
    page = folder / ".open.html"
    refresh = f'<meta http-equiv="refresh" content="0;url={html.escape(address)}">' if address else ""
    page.unlink(missing_ok=True)
    with open(os.open(page, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        file.write(PAGE.format(title=html.escape(title), text=html.escape(text), refresh=refresh))
    return webbrowser.open(page.resolve().as_uri())


def claim(folder: Path):
    """Занимает папку до конца работы. None — с ней уже работает другая копия программы."""
    lock = open(folder / ".lock", "a")  # noqa: SIM115 — файл держит замок, пока программа жива
    try:
        if fcntl:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return lock.close()
    return lock


def find_running(folder: Path, wait: float) -> str | None:
    """Адрес уже запущенной копии. Она могла начать запуск только что, поэтому ждём wait секунд."""
    deadline = time.monotonic() + wait
    while True:
        try:
            state = json.loads((folder / ".running.json").read_text(encoding="utf-8"))
            address = f"http://127.0.0.1:{state['port']}/?key={state['key']}"
            direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # мимо прокси организации
            with direct.open(address, timeout=max(wait, 1)):
                return address
        except (OSError, ValueError, KeyError):
            if time.monotonic() > deadline:
                return None
            time.sleep(0.3)


def listen(port: int | None) -> Server:
    """Без указанного порта берёт обычный, а если он занят (например, другим пользователем) — любой свободный."""
    try:
        return Server(("127.0.0.1", PORT if port is None else port), BaseHTTPRequestHandler)
    except OSError:
        if port is not None:
            raise SystemExit(f"порт {port} занят, укажите другой в --port") from None
        return Server(("127.0.0.1", 0), BaseHTTPRequestHandler)


def remember(folder: Path, port: int) -> str:
    """Записывает адрес и ключ для следующих запусков. Ключ постоянный, чтобы открытая страница пережила перезапуск."""
    path = folder / ".running.json"
    try:
        key = json.loads(path.read_text(encoding="utf-8"))["key"]
    except (OSError, ValueError, KeyError):
        key = secrets.token_urlsafe(24)
    draft = folder / ".running.tmp"
    draft.unlink(missing_ok=True)
    with open(os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        json.dump({"port": port, "key": key}, file)
    draft.replace(path)
    return key


def add_shortcut(source: Path, folder: Path) -> None:
    """Один раз кладёт значок на рабочий стол. Если человек его удалит, больше не навязывает."""
    done = folder / ".shortcut"
    if done.exists() or not source.exists():
        return
    home, places = Path.home(), []
    config = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "user-dirs.dirs"
    if config.exists():
        found = re.search(r'^XDG_DESKTOP_DIR="(.+)"', config.read_text(encoding="utf-8", errors="replace"), re.M)
        if found:
            places.append(Path(found[1].replace("$HOME", str(home))))
    for place in [*places, home / "Desktop", home / "Рабочий стол"]:
        if place.is_dir() and place.resolve() != home:
            target = place / source.name
            if not target.exists():
                shutil.copyfile(source, target)
                target.chmod(0o755)
            done.touch()
            return


def run(folder: str | Path, port: int | None = None, device: str = "cpu", browser: bool = True,
        backbone: str | Path | None = None, shortcut: str | Path | None = None) -> None:  # fmt: skip
    folder = Path(folder).expanduser()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = claim(folder)
    if not lock:
        address = find_running(folder, 60)
        if not address:
            show(folder, "Программа не отвечает", "Подождите минуту и откройте её снова. Не поможет — выйдите из системы.")
            raise SystemExit("программа уже запущена, но не отвечает")
        print(f"Программа уже открыта: {address}")
        if browser:
            show(folder, "Открываю программу", "Секунду…", address)
        return
    server = listen(port)
    try:
        address = f"http://127.0.0.1:{server.server_address[1]}/?key={remember(folder, server.server_address[1])}"
        print(f"Программа открывается: {address}\nСнимки и модели — в папке {folder.resolve()}\nЗакрыть — Ctrl+C", flush=True)
        if shortcut:
            add_shortcut(Path(shortcut), folder)
        if browser:
            show(folder, "Программа запускается", "Первый запуск может занять до минуты.", address)
        from .app import Workshop, handler

        server.RequestHandlerClass = handler(Workshop(folder, device, backbone=backbone), address.split("key=")[1])
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    except Exception as error:
        if browser:
            show(folder, "Программа не запустилась", f"Покажите это администратору: {type(error).__name__}: {error}")
        raise
    finally:
        server.server_close()
        lock.close()
    print("Закрыто")


def main() -> None:
    parser = argparse.ArgumentParser(description="Контроль изделий по фото годных образцов")
    parser.add_argument("--folder", default="~/Контроль изделий", help="где хранить снимки и модели")
    parser.add_argument("--port", type=int, help=f"по умолчанию {PORT}, а если он занят — любой свободный")
    parser.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    parser.add_argument("--backbone", help="файл основы; без него программа скачает её сама")
    parser.add_argument("--shortcut", help="файл .desktop, который один раз скопировать на рабочий стол")
    args = parser.parse_args()
    run(args.folder, args.port, "cpu", not args.no_browser, args.backbone, args.shortcut)


if __name__ == "__main__":
    main()
