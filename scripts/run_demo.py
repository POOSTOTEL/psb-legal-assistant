"""Прогоняет вопросы через настоящую модель и кладёт ответы рядом с эталонами.

Читает ключи из .env. Результат: dist/demo_run.csv (id, question, answer,
reference) и сводка по токенам — чтобы следить за расходом баланса.

Запуск:
    .venv\\Scripts\\python scripts\\run_demo.py            # все вопросы
    .venv\\Scripts\\python scripts\\run_demo.py 3 5 13     # только выбранные id
"""

from __future__ import annotations

import csv
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT / "submission"))

from la_pipeline import Assistant, parse_dialog  # noqa: E402


def read_csv(name: str, column: str) -> dict[str, str]:
    path = ROOT / "data" / name
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {row["id"]: row[column] for row in csv.DictReader(f)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    questions = read_csv("questions.csv", "question")
    references = read_csv("demo_output.csv", "answer")
    ids = sys.argv[1:] or list(questions)

    assistant = Assistant(ROOT / "data" / "knowledge-base.zip")
    if not assistant.client.available:
        sys.exit("В .env не заданы LLM_BASE_URL и LLM_API_KEY")

    usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    lock = threading.Lock()
    original = assistant.client._post

    def counted(path: str, key: str, payload: dict) -> dict:
        result = original(path, key, payload)
        stats = result.get("usage") or {}
        with lock:
            usage["calls"] += 1
            usage["prompt_tokens"] += int(stats.get("prompt_tokens", 0))
            usage["completion_tokens"] += int(stats.get("completion_tokens", 0))
        return result

    assistant.client._post = counted

    started = time.time()
    with ThreadPoolExecutor(max_workers=assistant.s.max_workers) as pool:
        results = list(pool.map(lambda qid: assistant.answer(parse_dialog(questions[qid])), ids))

    out = ROOT / "dist" / "demo_run.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(["id", "question", "answer", "reference", "status", "words"])
        for qid, result in zip(ids, results):
            writer.writerow([qid, questions[qid], result.answer, references.get(qid, ""),
                             result.status, len(result.answer.split())])

    for qid, result in zip(ids, results):
        print(f"\n=== {qid}. {' '.join(questions[qid].split())[-140:]}")
        print(f"ОТВЕТ ({len(result.answer.split())} сл., {result.status}): {result.answer}")
        if qid in references:
            print(f"ЭТАЛОН: {references[qid]}")
    print(f"\nВопросов: {len(ids)}, время: {time.time() - started:.0f} с, вызовов API: {usage['calls']}, "
          f"токенов на вход: {usage['prompt_tokens']}, на выход: {usage['completion_tokens']}")
    print(f"Таблица: {out}")


if __name__ == "__main__":
    main()
