"""Показывает, какие документы и фрагменты поиск отдаёт модели по каждому вопросу.

Работает без доступа к LLM (только BM25) — основной инструмент отладки поиска.

Запуск:
    .venv\\Scripts\\python scripts\\show_retrieval.py                 # все вопросы из data/questions.csv
    .venv\\Scripts\\python scripts\\show_retrieval.py "текст вопроса"  # один вопрос
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "submission"))

from la_pipeline import Assistant, parse_dialog  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    assistant = Assistant(ROOT / "data" / "knowledge-base.zip")
    if len(sys.argv) > 1:
        questions = [("-", " ".join(sys.argv[1:]))]
    else:
        with (ROOT / "data" / "questions.csv").open(encoding="utf-8-sig", newline="") as f:
            questions = [(row["id"], row["question"]) for row in csv.DictReader(f)]
    for qid, question in questions:
        units = assistant.retrieve(parse_dialog(question))
        print(f"\n=== {qid}. {' '.join(question.split())[:110]}")
        for unit in units:
            size = unit.end - unit.start
            where = "целиком" if unit.whole else (unit.label or "фрагмент")
            print(f"  [{unit.ref}] {unit.doc.title} — {where}, {size} симв.")
        print(f"  контекст: {sum(u.end - u.start for u in units)} симв.")


if __name__ == "__main__":
    main()
