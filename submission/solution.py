"""Точка входа сабмита ПСБ (Hack&Change 2026).

Читает DATA_DIR/questions.csv и DATA_DIR/knowledge-base.zip, отвечает на каждый
вопрос независимо и пишет submission.csv (id,answer) в рабочий каталог.

Вся логика лежит в корневых модулях la_*.py — платформа переносит в окружение
только корневые .py-файлы и requirements.txt.
"""

from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from la_config import env, load_settings
from la_pipeline import Assistant, one_line, parse_dialog
from la_prompts import FALLBACK_ANSWER

KB_NAMES = ("knowledge-base.zip", "kb.zip", "knowledge_base.zip")


def find_file(*names: str) -> Path:
    data_dir = Path(env("DATA_DIR", "data"))
    here = Path(__file__).resolve().parent
    for root in (data_dir, here / data_dir, here.parent / data_dir, Path.cwd()):
        for name in names:
            path = root / name
            if path.is_file():
                return path
    raise FileNotFoundError(f"Не найден ни один из файлов: {', '.join(names)}")


def load_questions(path: Path) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"id", "question"}.issubset(reader.fieldnames):
            raise ValueError("В questions.csv нужны колонки id и question")
        rows = [(str(r["id"]).strip(), str(r["question"] or "").strip()) for r in reader]
    rows = [(qid, q) for qid, q in rows if qid]
    if not rows:
        raise ValueError("В questions.csv нет вопросов")
    return rows


def write_submission(questions: list[tuple[str, str]], answers: list[str]) -> None:
    with open("submission.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(["id", "answer"])
        seen = set()
        for (qid, _), answer in zip(questions, answers):
            if qid in seen:            # ID в выходном файле не должны повторяться
                continue
            seen.add(qid)
            writer.writerow([qid, one_line(answer) or FALLBACK_ANSWER])


def main() -> None:
    started = time.time()
    settings = load_settings()
    if not settings.llm_available:
        raise SystemExit("Нужны LLM_BASE_URL и LLM_API_KEY (или OPENAI_BASE_URL / OPENAI_API_KEY)")

    questions = load_questions(find_file("questions.csv"))
    assistant = Assistant(find_file(*KB_NAMES), settings)
    answers = [FALLBACK_ANSWER] * len(questions)
    # Файл с заглушками создаётся сразу: даже при аварии на платформе будет валидный CSV.
    write_submission(questions, answers)
    print(f"Вопросов: {len(questions)}; потоков: {settings.max_workers}", flush=True)

    deadline = started + settings.time_budget_sec

    def work(position: int, question: str) -> tuple[int, str]:
        if time.time() > deadline:
            return position, FALLBACK_ANSWER
        try:
            return position, assistant.answer(parse_dialog(question)).answer
        except Exception as exc:  # noqa: BLE001 — один вопрос не должен ронять весь прогон
            print(f"Ошибка вопроса {position}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return position, FALLBACK_ANSWER

    with ThreadPoolExecutor(max_workers=settings.max_workers) as pool:
        futures = [pool.submit(work, i, q) for i, (_, q) in enumerate(questions)]
        for done, future in enumerate(as_completed(futures), 1):
            position, answer = future.result()
            answers[position] = answer
            if done % 10 == 0 or done == len(questions):
                write_submission(questions, answers)      # промежуточное сохранение
                print(f"Обработано {done}/{len(questions)} за {time.time() - started:.0f} с", flush=True)

    write_submission(questions, answers)
    print(f"Создан submission.csv: {len(questions)} ответов", flush=True)


if __name__ == "__main__":
    main()
