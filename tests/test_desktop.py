import json
import stat
import subprocess
import sys
import threading
import time
import urllib.request

import pytest

from blikdet import desktop


def ask(address, method="GET", headers=None):
    with urllib.request.urlopen(urllib.request.Request(address, headers=headers or {}, method=method), timeout=30) as a:
        return a.read().decode()


@pytest.fixture
def opened(monkeypatch):
    """Страницы, которые открыл бы браузер."""
    pages = []
    monkeypatch.setattr(desktop.webbrowser, "open", lambda address: pages.append(address) or True)
    return pages


def test_second_launch_opens_the_running_copy(tmp_path, opened, capsys):
    folder = tmp_path / "Контроль изделий"
    first = threading.Thread(target=desktop.run, args=(folder, 0))
    first.start()
    while not opened:
        time.sleep(0.05)
    desktop.run(folder, 0)  # сразу вернулась, хотя первая ещё загружается
    assert "уже открыта" in capsys.readouterr().out and len(opened) == 2
    state = json.loads((folder / ".running.json").read_text())
    page = (folder / ".open.html").read_text(encoding="utf-8")
    assert f"127.0.0.1:{state['port']}/?key={state['key']}" in page and state["key"] not in "".join(opened)
    for secret in (".running.json", ".open.html"):
        assert stat.S_IMODE((folder / secret).stat().st_mode) == 0o600
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700

    base = f"http://127.0.0.1:{state['port']}"
    assert "Контроль изделий" in ask(f"{base}/?key={state['key']}")
    ask(f"{base}/api/quit", "POST", {"X-Blikdet": "1", "Cookie": f"blikdet-{state['port']}={state['key']}"})
    first.join(20)
    assert not first.is_alive()
    lock = desktop.claim(folder)  # папка снова свободна, а ключ прежний
    assert lock and desktop.remember(folder, 1) == state["key"]
    lock.close()


def test_busy_port_is_replaced_unless_asked_for(monkeypatch):
    with desktop.listen(0) as taken:
        port = taken.server_address[1]
        monkeypatch.setattr(desktop, "PORT", port)
        with desktop.listen(None) as other:
            assert other.server_address[1] != port
        with pytest.raises(SystemExit, match="занят"):
            desktop.listen(port)


def test_failed_start_is_shown(tmp_path, opened, monkeypatch):
    monkeypatch.setitem(sys.modules, "blikdet.app", None)
    with pytest.raises(ImportError):
        desktop.run(tmp_path / "x", 0)
    assert "не запустилась" in (tmp_path / "x" / ".open.html").read_text(encoding="utf-8")


def test_shortcut_is_offered_once(tmp_path, monkeypatch):
    home, folder, source = tmp_path / "home", tmp_path / "data", tmp_path / "blik-control.desktop"
    (home / ".config").mkdir(parents=True)
    (home / "Мой стол").mkdir()
    folder.mkdir()
    source.write_text("[Desktop Entry]\n")
    (home / ".config" / "user-dirs.dirs").write_text('XDG_DESKTOP_DIR="$HOME/Мой стол"\n', encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    icon = home / "Мой стол" / source.name
    desktop.add_shortcut(source, folder)
    assert icon.read_text() == source.read_text() and icon.stat().st_mode & stat.S_IXUSR
    icon.unlink()
    desktop.add_shortcut(source, folder)
    assert not icon.exists()


def test_program_needs_only_light_libraries():
    """В установочный пакет эти библиотеки не входят."""
    code = "import sys, blikdet.app; print([m for m in ('scipy', 'torchvision', 'pycocotools') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "[]"
