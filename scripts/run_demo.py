"""Прогон демо-вопросов через модель, ответы кладутся рядом с эталонами.

    python scripts/run_demo.py          все вопросы из data/questions.csv
    python scripts/run_demo.py 3 5 13   только выбранные id

Результат в dist/demo_run.csv.
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

from common import DATA, DIST, KB, count_tokens, read_csv, write_csv
from la_pipeline import Assistant, parse_dialog


def main():
    questions = {row["id"]: row["question"] for row in read_csv(DATA / "questions.csv")}
    references = {row["id"]: row["answer"] for row in read_csv(DATA / "demo_output.csv")}
    ids = sys.argv[1:] or list(questions)

    assistant = Assistant(KB)
    if not assistant.client.available:
        sys.exit("в .env не заданы LLM_BASE_URL и LLM_API_KEY")
    usage = count_tokens(assistant.client)

    started = time.time()
    with ThreadPoolExecutor(max_workers=assistant.s.max_workers) as pool:
        results = list(pool.map(lambda qid: assistant.answer(parse_dialog(questions[qid])), ids))

    rows = []
    for qid, result in zip(ids, results):
        words = len(result.answer.split())
        rows.append([qid, questions[qid], result.answer, references.get(qid, ""), result.status, words])
        print(f"\n=== {qid}. {' '.join(questions[qid].split())[-140:]}")
        print(f"ОТВЕТ ({words} сл., {result.status}): {result.answer}")
        if qid in references:
            print(f"ЭТАЛОН: {references[qid]}")
    write_csv(DIST / "demo_run.csv", ["id", "question", "answer", "reference", "status", "words"], rows)

    print(f"\nвопросов: {len(ids)}, время: {time.time() - started:.0f} с, "
          f"токенов: {usage['in']} на вход, {usage['out']} на выход")


if __name__ == "__main__":
    main()
