import csv
import io
import json
import threading
import time
import urllib.error
import urllib.request
import zipfile
from urllib.parse import quote

import cv2
import numpy as np
import pytest
import torch

from blikdet import reference
from blikdet.app import Workshop, handler
from blikdet.desktop import Server
from blikdet.reference import Reference


KEY = "secret-key"


def photo(seed, spot=False):
    rng = np.random.default_rng(seed)
    image = np.full((240, 320, 3), 60, np.uint8)
    cv2.circle(image, (160 + int(rng.integers(-3, 4)), 120), 80, (190, 190, 190), -1)
    if spot:
        cv2.rectangle(image, (190, 90), (215, 115), (0, 0, 255), -1)
    return cv2.imencode(".png", np.clip(image + rng.normal(0, 3, image.shape), 0, 255).astype(np.uint8))[1].tobytes()


class Client:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{port}"
        self.cookie = f"blikdet-{port}={KEY}"

    def raw(self, method, path, body=None, headers=None):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        headers = {"X-Blikdet": "1"} if headers is None else headers
        headers = {"Cookie": self.cookie, **headers}
        request = urllib.request.Request(self.base + path, body, headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=30) as answer:
                return answer.status, answer.read(), answer.headers
        except urllib.error.HTTPError as error:
            return error.code, error.read(), error.headers

    def __call__(self, method, path, body=None):
        status, data, _ = self.raw(method, "/api/products" + path, body)
        return status, json.loads(data)

    def learned(self, product, false_alarms=0.03):
        assert self("POST", f"/{product}/learn", {"false_alarms": false_alarms}) == (200, None)
        for _ in range(300):
            content = self("GET", f"/{product}")[1]
            if content["job"]["state"] != "running":
                assert content["job"]["state"] == "done", content["job"]
                return content
            time.sleep(0.1)
        raise AssertionError("обучение не закончилось")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(reference, "BANK", 300)
    monkeypatch.setattr(reference, "CANDIDATES", 1500)
    folder = tmp_path / "изделия"
    folder.mkdir()
    torch.manual_seed(0)
    torch.save(Reference(256).backbone.state_dict(), folder / "b4.pth")
    server = Server(("127.0.0.1", 0), handler(Workshop(folder, image_size=256), KEY))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = Client(server.server_address[1])
    client.folder = folder
    yield client
    server.shutdown()
    server.server_close()


@pytest.fixture
def product(client):
    """Изделие с двенадцатью годными фото."""
    number = client("POST", "", {"name": "Крышка редуктора"})[1]["id"]
    for k in range(12):
        assert client("POST", f"/{number}/good?name={quote(f'годное {k}.png')}", photo(k))[0] == 200
    return number


def test_the_whole_way(client, product):
    before = client("GET", f"/{product}")[1]
    assert before["good_count"] == 12 and before["learned"] is None
    assert client("POST", f"/{product}/checks?name=a.png", photo(100))[0] == 409  # модели ещё нет

    after = client.learned(product)
    assert after["learned"]["count"] == 12 and not after["stale"] and after["job"]["progress"] == 1

    status, fine = client("POST", f"/{product}/checks?name={quote('целая.png')}", photo(100))
    assert status == 200 and not fine["reject"] and fine["boxes"] == []
    spoiled = client("POST", f"/{product}/checks?name={quote('пятно.png')}", photo(101, spot=True))[1]
    assert spoiled["reject"] and spoiled["name"] == "пятно.png"
    assert any(x * 320 < 202 < (x + w) * 320 and y * 240 < 102 < (y + h) * 240 for x, y, w, h in spoiled["boxes"])

    client("POST", f"/{product}/checks/{spoiled['id']}", {"mark": "bad"})
    _, data, headers = client.raw("GET", f"/api/products/{product}/report")
    rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig")), delimiter=";"))
    assert [r[:2] for r in rows[1:]] == [["целая.png", "годное"], ["пятно.png", "брак"]]
    assert rows[2][3] == "брак" and "," in rows[2][2] and quote("Крышка") in headers["Content-Disposition"]

    archive = zipfile.ZipFile(io.BytesIO(client.raw("GET", f"/api/products/{product}/defects")[1]))
    assert archive.read("images/пятно.png") == photo(101, spot=True)
    assert len(json.loads(archive.read("annotations.json"))["annotations"]) == len(spoiled["boxes"])


def test_false_alarm_goes_to_the_good_photos_and_is_learned(client, product):
    client.learned(product)
    wrong = client("POST", f"/{product}/checks?name=b.png", photo(101, spot=True))[1]
    other = client("POST", f"/{product}/checks?name=c.png", photo(102, spot=True))[1]
    client("POST", f"/{product}/checks/{wrong['id']}", {"mark": "good"})
    content = client("GET", f"/{product}")[1]
    assert content["stale"] and content["good_count"] == 13

    client("POST", f"/{product}/checks/{wrong['id']}", {"mark": None})  # передумали
    content = client("GET", f"/{product}")[1]
    assert not content["stale"] and content["good_count"] == 12

    client("POST", f"/{product}/checks/{wrong['id']}", {"mark": "good"})
    content = client.learned(product)
    assert content["learned"]["count"] == 13 and [o["id"] for o in content["learned"]["odd"]] == [wrong["id"]]
    again = next(c for c in content["checks"] if c["id"] == other["id"])
    assert again["deviation"] != other["deviation"] and again["mark"] is None  # перепроверено новой моделью

    client("POST", f"/{product}/good/{wrong['id']}", {})
    assert client("GET", f"/{product}")[1]["learned"]["odd"] == []


def test_photos_are_kept_once_and_removed_when_unused(client, product):
    photos = client.folder / product / "photos"
    assert client("POST", f"/{product}/good?name=copy.png", photo(3))[0] == 409
    first = client("GET", f"/{product}")[1]["good"][0]
    assert client("DELETE", f"/{product}/good/{first['id']}")[0] == 200
    assert len(list(photos.iterdir())) == 11
    assert client.raw("GET", f"/api/products/{product}/photos/{first['id']}")[0] == 404
    assert client("DELETE", f"/{product}")[0] == 200
    assert not (client.folder / product).exists() and client("GET", "")[1] == []


def test_state_survives_a_restart(client, product):
    client.learned(product)
    reopened = Workshop(client.folder, image_size=256)
    assert reopened.product(product)["learned"]["count"] == 12
    assert reopened.check(product, "d.png", photo(101, spot=True))["reject"]


def test_pictures_are_small_jpegs(client, product):
    first = client("GET", f"/{product}")[1]["good"][0]["id"]
    _, data, headers = client.raw("GET", f"/api/products/{product}/photos/{first}?w=100")
    assert headers["Content-Type"] == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape == (75, 100, 3)


def test_refusals_are_clear(client):
    number = client("POST", "", {"name": "  Втулка  "})[1]["id"]
    assert client("POST", "", {"name": "втулка"})[0] == 409
    assert client("POST", "", {"name": " "})[0] == 400
    status, content = client("POST", f"/{number}/good?name=a.heic", b"not a photo")
    assert status == 415 and "JPEG" in content["error"]
    status, content = client("POST", f"/{number}/learn", {"false_alarms": 0.03})
    assert status == 400 and "хотя бы 10" in content["error"]
    assert client("POST", f"/{number}/learn", {"false_alarms": 0.5})[0] == 400
    assert client("GET", "/00000000")[0] == 404
    assert client("GET", f"/{number}/report")[0] == 404


def test_failed_learning_is_reported(client, product):
    (client.folder / "b4.pth").write_bytes(b"broken")
    client("POST", f"/{product}/learn", {"false_alarms": 0.03})
    for _ in range(100):
        job = client("GET", f"/{product}")[1]["job"]
        if job["state"] != "running":
            break
        time.sleep(0.05)
    assert job["state"] == "failed" and job["error"]


def test_other_pages_cannot_use_the_program(client, product):
    path = f"/api/products/{product}"
    assert client.raw("DELETE", path, headers={})[0] == 403
    assert client.raw("POST", "/api/products", {"name": "x"}, headers={"Content-Type": "text/plain"})[0] == 403
    assert client.raw("GET", path, headers={"Host": "evil.example"})[0] == 403
    for inside in ("../../etc", "..%2F..%2Fetc", "%2e%2e"):
        assert client.raw("GET", f"/api/products/{inside}")[0] == 404
        assert client.raw("GET", f"{path}/photos/{inside}")[0] == 404
    status, content = client("POST", f"/{product}/good?name={quote('../../x.png')}", photo(50))
    assert status == 200 and content["name"] == "x.png" and content["file"] == content["id"] + ".png"
    assert client.raw("GET", "/")[0] == 200


def test_other_users_need_the_key(client, product):
    """На одном компьютере бывает несколько пользователей: чужую программу открыть нельзя."""
    for headers in ({"Cookie": ""}, {"Cookie": client.cookie + "x"}, {"Cookie": "другое".encode().decode("latin-1")}):
        status, page, _ = client.raw("GET", "/", headers=headers)
        assert status == 403 and "значком" in page.decode() and "<title>" in page.decode()
        assert client.raw("GET", "/api/products", headers=headers)[0] == 403
        assert client.raw("POST", "/api/quit", {}, headers={"X-Blikdet": "1", **headers})[0] == 403
    assert client.raw("GET", "/?key=wrong", headers={"Cookie": ""})[0] == 403
    status, _, answer = client.raw("GET", f"/?key={KEY}", headers={"Cookie": ""})
    assert status == 200 and client.cookie in answer["Set-Cookie"] and "HttpOnly; SameSite=Lax" in answer["Set-Cookie"]
    assert client.raw("GET", "/")[2]["Set-Cookie"] is None
