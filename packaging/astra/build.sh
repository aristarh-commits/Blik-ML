#!/bin/bash
# Собирает установочный пакет для Astra Linux 1.7 и 1.8 (x86-64). Внутри всё нужное: Python, библиотеки и основа модели,
# поэтому на компьютере пользователя интернет не требуется.
#
#   packaging/astra/build.sh [папка для пакета]
#
# Нужны Linux x86-64 с glibc 2.28+, curl, dpkg-deb и интернет.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
project=$(cd "$here/../.." && pwd)
output=$(mkdir -p "${1:-$project/dist}" && cd "${1:-$project/dist}" && pwd)
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$project/pyproject.toml")

python_url=https://github.com/astral-sh/python-build-standalone/releases/download/20260901/cpython-3.12.14%2B20260901-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
python_sha=72748da13197c1fb161e3afeef20a6a385ff24f2165e6e2758e47008e7faba4c

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
root=$work/root
app=$root/opt/blik-control
mkdir -p "$app" "$root/DEBIAN"

echo "Python"
curl -fsSL --retry 3 -o "$work/python.tar.gz" "$python_url"
echo "$python_sha  $work/python.tar.gz" | sha256sum -c --quiet
tar -xzf "$work/python.tar.gz" -C "$app" --strip-components=1
python=$app/bin/python3
site=$("$python" -I -c 'import site; print(site.getsitepackages()[0])')

echo "Библиотеки"
"$python" -I -m pip install --quiet --disable-pip-version-check --no-deps --only-binary=:all: --require-hashes --no-compile \
  -r "$here/requirements.txt"

echo "Программа"
mkdir "$work/source"
cp -r "$project/pyproject.toml" "$project/README.md" "$project/src" "$work/source/"
rm -rf "$work"/source/src/*.egg-info
"$python" -I -m pip install --quiet --disable-pip-version-check --no-deps --no-compile "$work/source"
"$python" -I -c 'import sys; from blikdet.reference import fetch_backbone; fetch_backbone(sys.argv[1])' "$app/b4.pth" 2>/dev/null

echo "Лишнее: сборка расширений, тесты, установщик пакетов, графика Tk"
"$python" -I -m pip uninstall --quiet --yes pip
library=$(dirname "$site")
rm -rf "$app/include" "$app/share" "$app"/lib/{pkgconfig,itcl*,tcl*,tk*,thread*,libtcl*,libtk*} \
  "$library"/{ensurepip,idlelib,tkinter,turtledemo,test,lib2to3} "$library"/lib-dynload/_tkinter*.so \
  "$site"/torch/{include,share,test} "$site/bin" "$app"/bin/{blikdet,torchrun,torchfrtrace,f2py,numpy-config,pip*,idle*,2to3*,pydoc*,python*-config}
find "$site/torch/bin" -mindepth 1 ! -name torch_shm_manager -delete  # этот файл PyTorch требует при запуске
find "$app" -name __pycache__ -prune -exec rm -rf {} +
# готовый байт-код: обычный пользователь записать его в /opt не сможет, и каждый запуск был бы медленным
"$python" -I -m compileall -q -j 0 --invalidation-mode unchecked-hash -s "$root" "$library" || true

install -Dm644 "$here/blik-control.desktop" "$root/usr/share/applications/blik-control.desktop"
install -Dm644 "$here/blik-control.svg" "$root/usr/share/icons/hicolor/scalable/apps/blik-control.svg"
install -Dm644 "$here/blik-control.png" "$root/usr/share/icons/hicolor/128x128/apps/blik-control.png"
install -Dm644 "$here/copyright" "$root/usr/share/doc/blik-control/copyright"

cat > "$root/DEBIAN/control" <<CONTROL
Package: blik-control
Version: $version
Architecture: amd64
Maintainer: Blik-ML <blik-ml@localhost>
Installed-Size: $(du -sk --apparent-size "$root" | cut -f1)
Depends: libc6 (>= 2.28), libstdc++6 (>= 8), xdg-utils
Section: science
Priority: optional
Description: Контроль изделий: поиск брака по фото годных образцов
 Программа запоминает годные изделия по фотографиям и отмечает всё, что на них не похоже.
 Работает в браузере, но только на этом компьютере: интернет и видеокарта не нужны.
CONTROL

echo "Упаковка"
chmod -R u=rwX,go=rX "$root"
package=$output/blik-control_${version}_amd64.deb
dpkg-deb --root-owner-group -Zxz -z6 --build "$root" "$package" > /dev/null
ls -lh "$package"
