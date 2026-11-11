"""Собирает ZIP-сабмит для платформы: dist/submission.zip.

По регламенту в корне архива (без внешней папки) должны лежать solution.py,
requirements.txt и дополнительные корневые .py-модули. Готовый индекс
эмбеддингов (la_index_*.npy), если он есть в submission/, тоже кладётся в корень.

Запуск:  .venv\\Scripts\\python scripts\\build_submission.py
"""

from __future__ import annotations

import ast
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "submission"
OUT = ROOT / "dist" / "submission.zip"
MAX_BYTES = 128 * 1024 * 1024
ALLOWED = ROOT / "docs" / "platform-requirements.txt"


def check_requirements() -> None:
    allowed = {line.strip() for line in ALLOWED.read_text(encoding="utf-8").splitlines() if line.strip()}
    used = [line.strip() for line in (SRC / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]
    extra = [line for line in used if line not in allowed]
    if extra:
        sys.exit(f"В requirements.txt есть пакеты/версии вне разрешённого набора: {extra}")


def check_imports(files: list[Path]) -> None:
    """Ловит забытые модули и синтаксические ошибки до траты попытки сабмита."""
    local = {path.stem for path in files}
    allowed_roots = {"httpx", "numpy"} | local
    stdlib = set(sys.stdlib_module_names)
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for name in names:
                root = name.split(".")[0]
                if root not in stdlib and root not in allowed_roots:
                    sys.exit(f"{path.name}: импорт «{name}» не покрыт submission/requirements.txt")


def main() -> None:
    files = sorted(SRC.glob("*.py"))
    if not (SRC / "solution.py").is_file():
        sys.exit("Нет submission/solution.py")
    check_requirements()
    check_imports(files)
    extras = sorted(SRC.glob("la_index_*.npy"))
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in [*files, SRC / "requirements.txt", *extras]:
            archive.write(path, path.name)
    size = OUT.stat().st_size
    if size > MAX_BYTES:
        sys.exit(f"Архив {size / 1e6:.1f} МБ превышает лимит 128 МБ")
    print(f"Готово: {OUT} ({size / 1024:.0f} КБ)")
    for name in zipfile.ZipFile(OUT).namelist():
        print("  ", name)


if __name__ == "__main__":
    main()
