"""Собирает dist/submission.zip для платформы.

Платформа берет только файлы из корня архива: solution.py, остальные .py и requirements.txt.
Если в submission/ лежит готовый индекс la_index_*.npy, он тоже попадет в архив.
"""

import ast
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "submission"
OUT = ROOT / "dist" / "submission.zip"
ALLOWED = ROOT / "docs" / "platform-requirements.txt"
MAX_SIZE = 128 * 1024 * 1024


def read_requirements(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def check_imports(files, packages):
    """Все импорты должны быть из stdlib, из requirements.txt или из соседних модулей."""
    known = set(sys.stdlib_module_names) | set(packages) | {f.stem for f in files}
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                if name.split(".")[0] not in known:
                    sys.exit(f"{path.name}: импорт {name} не покрыт requirements.txt")


def main():
    files = sorted(SRC.glob("*.py"))
    if SRC / "solution.py" not in files:
        sys.exit("нет submission/solution.py")

    requirements = read_requirements(SRC / "requirements.txt")
    extra = set(requirements) - set(read_requirements(ALLOWED))
    if extra:
        sys.exit(f"пакеты не из разрешенного списка: {sorted(extra)}")
    check_imports(files, [line.split("==")[0] for line in requirements])

    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in [*files, SRC / "requirements.txt", *sorted(SRC.glob("la_index_*.npy"))]:
            archive.write(path, path.name)

    size = OUT.stat().st_size
    if size > MAX_SIZE:
        sys.exit(f"архив {size / 1e6:.1f} МБ, лимит 128 МБ")
    print(f"{OUT} ({size / 1024:.0f} КБ)")
    for name in zipfile.ZipFile(OUT).namelist():
        print("  " + name)


if __name__ == "__main__":
    main()
