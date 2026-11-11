"""Точка входа сабмита: читает questions.csv и базу знаний, пишет submission.csv."""

import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from la_config import env, load_settings
from la_llm import ApiClient
from la_pipeline import Assistant, one_line, parse_dialog
from la_prompts import FALLBACK_ANSWER

KB_NAMES = ("knowledge-base.zip", "kb.zip", "knowledge_base.zip")
HARD_STOP_SEC = 60


def find_file(*names):
    data_dir = Path(env("DATA_DIR", "data"))
    here = Path(__file__).resolve().parent
    # here.parent нужен для локального запуска из корня репозитория
    for root in (data_dir, here / data_dir, here.parent / data_dir):
        for name in names:
            if (root / name).is_file():
                return root / name
    raise FileNotFoundError(f"не найден файл: {', '.join(names)}")


def load_questions(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"id", "question"} <= set(reader.fieldnames):
            raise ValueError("в questions.csv нужны колонки id и question")
        rows = [(row["id"].strip(), (row["question"] or "").strip()) for row in reader]
    rows = [(qid, question) for qid, question in rows if qid]
    if not rows:
        raise ValueError("в questions.csv нет вопросов")
    return rows


def write_submission(questions, answers):
    with open("submission.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(["id", "answer"])
        seen = set()
        for (qid, _), answer in zip(questions, answers):
            if qid in seen:
                continue
            seen.add(qid)
            writer.writerow([qid, one_line(answer) or FALLBACK_ANSWER])


def main():
    started = time.time()
    settings = load_settings()
    if not settings.llm_available:
        sys.exit("нужны LLM_BASE_URL и LLM_API_KEY")

    questions = load_questions(find_file("questions.csv"))
    answers = [FALLBACK_ANSWER] * len(questions)
    # сразу пишем файл с заглушками: если прогон упадет или зависнет, останется валидный csv
    write_submission(questions, answers)

    # после deadline новые вопросы не берем, а клиент еще минуту дорабатывает начатые
    deadline = started + settings.time_budget_sec
    client = ApiClient(settings)
    client.deadline = deadline + HARD_STOP_SEC
    assistant = Assistant(find_file(*KB_NAMES), settings, client)
    print(f"вопросов: {len(questions)}, потоков: {settings.max_workers}", flush=True)

    def work(position, question):
        if time.time() > deadline:
            return position, FALLBACK_ANSWER
        try:
            return position, assistant.answer(parse_dialog(question)).answer
        except Exception as exc:
            print(f"вопрос {position}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return position, FALLBACK_ANSWER

    with ThreadPoolExecutor(max_workers=settings.max_workers) as pool:
        futures = [pool.submit(work, i, q) for i, (_, q) in enumerate(questions)]
        for done, future in enumerate(as_completed(futures), 1):
            position, answer = future.result()
            answers[position] = answer
            if done % 10 == 0 or done == len(questions):
                write_submission(questions, answers)
                print(f"обработано {done}/{len(questions)}, {time.time() - started:.0f} с", flush=True)

    print(f"submission.csv готов: {len(questions)} ответов", flush=True)


if __name__ == "__main__":
    main()
