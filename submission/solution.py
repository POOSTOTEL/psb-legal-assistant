"""Точка входа сабмита: читает questions.csv и базу знаний, пишет submission.csv."""

import csv
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from la_config import env, load_settings
from la_llm import ApiClient
from la_pipeline import Assistant, one_line, parse_dialog
from la_prompts import FALLBACK_ANSWER

KB_NAMES = ("knowledge-base.zip", "kb.zip", "knowledge_base.zip")
HARD_STOP_SEC = 60
WATCHDOG_SEC = 45        # через столько после жесткой остановки процесс завершается сам
PACE_AFTER = 8           # после стольких ответов начинаем оценивать, хватит ли времени
PACE_RESERVE = 0.85      # на оставшиеся вопросы закладываем не весь остаток времени
RETRY_ROUNDS = 2         # сколько раз возвращаемся к вопросам, оставшимся без ответа
RETRY_MIN_SEC = 60       # и только если до срока осталось не меньше этого
OUTPUT = "submission.csv"


def find_file(*names):
    data_dir = Path(env("DATA_DIR", "data"))
    here = Path(__file__).resolve().parent
    # here.parent нужен для локального запуска из корня репозитория
    for root in (data_dir, here / data_dir, here.parent / data_dir):
        for name in names:
            if (root / name).is_file():
                return root / name
    raise FileNotFoundError(f"не найден файл: {', '.join(names)}")


def read_text(path) -> str:
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace")


def load_questions(path):
    csv.field_size_limit(10 ** 9)   # диалог может быть длиннее стандартного предела поля
    text = read_text(path)
    header = text.split("\n", 1)[0]
    delimiter = ";" if ";" in header and "," not in header else ","
    reader = csv.reader(text.splitlines(keepends=True), delimiter=delimiter)
    names = [name.strip().lower() for name in next(reader, [])]
    if "id" not in names or "question" not in names:
        raise ValueError("в questions.csv нужны колонки id и question")
    id_at, question_at = names.index("id"), names.index("question")

    rows = []
    for row in reader:
        if len(row) > max(id_at, question_at) and row[id_at].strip():
            rows.append((row[id_at].strip(), row[question_at].strip()))
    if not rows:
        raise ValueError("в questions.csv нет вопросов")
    return rows


def write_submission(questions, answers):
    # пишем во временный файл: если процесс убьют посреди записи, прежний файл останется целым
    tmp = OUTPUT + ".tmp"
    with open(tmp, "w", encoding="utf-8", errors="replace", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(["id", "answer"])
        seen = set()
        for (qid, _), answer in zip(questions, answers):
            if qid in seen:
                continue
            seen.add(qid)
            writer.writerow([qid, one_line(answer) or FALLBACK_ANSWER])
    os.replace(tmp, OUTPUT)


def main():
    started = time.time()
    for stream in (sys.stdout, sys.stderr):
        # в контейнере локаль может быть не UTF-8, а в логах кириллица
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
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

    def stop_anyway():
        # запрос может висеть дольше своего таймаута, поэтому выходим сами, сохранив готовое
        print("время вышло, сохраняю готовые ответы", flush=True)
        write_submission(questions, answers)
        os._exit(0)

    watchdog = threading.Timer(settings.time_budget_sec + HARD_STOP_SEC + WATCHDOG_SEC, stop_anyway)
    watchdog.daemon = True
    watchdog.start()

    assistant = Assistant(find_file(*KB_NAMES), settings, client)
    print(f"вопросов: {len(questions)}, потоков: {settings.max_workers}", flush=True)
    answering = time.time()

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
            if done >= PACE_AFTER:
                # если в прежнем темпе не успеваем, отвечаем по одному разу вместо трех
                need = (len(questions) - done) * (time.time() - answering) / done
                hurry = need > (deadline - time.time()) * PACE_RESERVE
                if hurry and not assistant.hurry:
                    print("не успеваем к сроку, перехожу на один ответ модели на вопрос", flush=True)
                assistant.hurry = hurry
            if done % 10 == 0 or done == len(questions):
                write_submission(questions, answers)
                print(f"обработано {done}/{len(questions)}, {time.time() - started:.0f} с", flush=True)

    # Сервис модели иногда на минуту перестает отвечать, и вопросы этой минуты остаются
    # без ответа. Пока есть время, спрашиваем их еще раз.
    for attempt in range(RETRY_ROUNDS):
        missed = [i for i, answer in enumerate(answers) if answer == FALLBACK_ANSWER]
        if not missed or time.time() > deadline - RETRY_MIN_SEC:
            break
        print(f"без ответа осталось {len(missed)}, повторяю", flush=True)
        with ThreadPoolExecutor(max_workers=settings.max_workers) as pool:
            for position, answer in pool.map(lambda i: work(i, questions[i][1]), missed):
                answers[position] = answer
        write_submission(questions, answers)

    watchdog.cancel()
    fallbacks = sum(answer == FALLBACK_ANSWER for answer in answers)
    print(f"без ответа: {fallbacks}, сбоев реранкера: {client.failures['rerank']}, "
          f"сбоев эмбеддинга запроса: {client.failures['query_embedding']}, "
          f"векторный поиск: {'да' if assistant.embeddings_ready else 'нет'}", flush=True)
    print(f"submission.csv готов: {len(questions)} ответов", flush=True)


if __name__ == "__main__":
    main()
