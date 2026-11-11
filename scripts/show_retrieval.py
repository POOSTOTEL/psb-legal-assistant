"""Показывает, какие документы поиск отдает модели. Модель не вызывается.

    python scripts/show_retrieval.py                  все вопросы из data/questions.csv
    python scripts/show_retrieval.py "текст вопроса"
"""

import sys

from common import DATA, KB, read_csv
from la_pipeline import Assistant, parse_dialog


def main():
    assistant = Assistant(KB)
    if len(sys.argv) > 1:
        questions = [("-", " ".join(sys.argv[1:]))]
    else:
        questions = [(row["id"], row["question"]) for row in read_csv(DATA / "questions.csv")]

    for qid, question in questions:
        units = assistant.retrieve(parse_dialog(question))
        print(f"\n=== {qid}. {' '.join(question.split())[:110]}")
        total = 0
        for unit in units:
            size = len(unit.body())
            total += size
            where = "целиком" if unit.whole else (unit.label or "фрагмент")
            print(f"  [{unit.ref}] {unit.doc.title}: {where}, {size} симв.")
        print(f"  всего: {total} симв.")


if __name__ == "__main__":
    main()
