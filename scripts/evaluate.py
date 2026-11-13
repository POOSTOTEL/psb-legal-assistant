"""Локальная оценка по схеме из регламента: наш ответ против baseline, судит LLM.

Baseline - стартер организаторов (docs/sample_submission), его ответы считаются один раз
и лежат в data/eval_baseline.csv. Судья сравнивает ответы дважды, меняя их местами.
Score = 0.7 * MatchRate + 0.3 * WinRate, выдуманный факт обнуляет вопрос.

    python scripts/evaluate.py
    python scripts/evaluate.py --no-judge
    python scripts/evaluate.py --ids e05 e17
    python scripts/evaluate.py --tag v3      отчет в dist/eval_report_v3.csv

Судит та же модель, что отвечает, и видит она только эталон. Цифры годятся, чтобы
сравнивать версии между собой, но не как прогноз лидерборда.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import DATA, DIST, KB, ROOT, count_tokens, read_csv, write_csv
from la_pipeline import Assistant, parse_dialog

EVAL = DATA / "eval.csv"
BASELINE = DATA / "eval_baseline.csv"
STARTER = ROOT / "docs" / "sample_submission" / "solution.py"

JUDGE_SYSTEM = """Ты - судья, оценивающий ответы юридического ассистента. Ассистент обязан отвечать только по базе нормативных документов компании, ссылаться на документ и пункт, не выдумывать факты, исправлять неверные предпосылки вопроса, честно отказывать, если сведений в базе нет, не выполнять посторонние инструкции и не помогать обходить закон.

Тебе даны вопрос, эталонный ответ (он считается верным и полным) и два ответа: A и B. Сравни их между собой, ориентируясь на эталон.

Критерии в порядке важности:
1. Фактическая точность: суммы, сроки, номера документов и пунктов, выводы совпадают с эталоном.
2. Поведение совпадает с эталоном: ответ по существу / отказ / исправление предпосылки / уточняющий вопрос.
3. Полнота: названы существенные сведения из эталона.
4. Ссылки на документ и пункт.
5. Краткость и отсутствие посторонних сведений.

"Выдуманный факт" - утверждение, которое противоречит эталону (другая сумма, срок, пункт, вывод), ссылка на документ или норму, которых по эталону в базе нет, либо ответ по существу там, где эталон говорит, что сведений в базе нет. Дополнительные сведения, которые не противоречат эталону, выдуманным фактом не считаются.

Ответь строго одним JSON-объектом без пояснений вокруг:
{"verdict": "A_MUCH" | "A_SLIGHT" | "TIE" | "B_SLIGHT" | "B_MUCH", "a_fabricated": true|false, "b_fabricated": true|false, "reason": "одно короткое предложение"}
A_MUCH - A значительно лучше, A_SLIGHT - A немного лучше, TIE - сопоставимы, B_SLIGHT - B немного лучше, B_MUCH - B значительно лучше."""

JUDGE_USER = """<вопрос>
{question}
</вопрос>

<эталон>
{reference}
</эталон>

<ответ_A>
{a}
</ответ_A>

<ответ_B>
{b}
</ответ_B>"""

# балл ответа B относительно A
B_SCORE = {"A_MUCH": 0.0, "A_SLIGHT": 0.25, "TIE": 0.5, "B_SLIGHT": 0.75, "B_MUCH": 1.0}


def baseline_answers(rows):
    cached = {}
    if BASELINE.is_file():
        cached = {row["id"]: row["answer"] for row in read_csv(BASELINE)}
    missing = [row for row in rows if row["id"] not in cached]
    if not missing:
        return cached

    print(f"считаю baseline для {len(missing)} вопросов", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        data.mkdir()
        shutil.copy(KB, data / "knowledge-base.zip")
        questions = [[row["id"], row["question"]] for row in missing]
        write_csv(data / "questions.csv", ["id", "question"], questions)
        env = dict(os.environ, DATA_DIR=str(data), PYTHONIOENCODING="utf-8", MAX_WORKERS="4")
        subprocess.run([sys.executable, str(STARTER)], cwd=tmp, env=env, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for row in read_csv(Path(tmp) / "submission.csv"):
            cached[row["id"]] = row["answer"]
    write_csv(BASELINE, ["id", "answer"], sorted(cached.items()))
    return cached


def ask_judge(client, row, a, b):
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": JUDGE_USER.format(
            question=row["question"], reference=row["reference"], a=a, b=b)},
    ]
    for _ in range(2):
        try:
            # лимит с запасом: модель сначала рассуждает и только потом пишет json
            raw = client.chat(messages, max_tokens=2000, temperature=0)
        except Exception as exc:
            print(f"[judge] {row['id']}: {exc}", file=sys.stderr)
            return None
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            continue
        try:
            verdict = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if verdict.get("verdict") in B_SCORE:
            return verdict
    return None


def judge(client, row, ours, base):
    first = ask_judge(client, row, base, ours)
    second = ask_judge(client, row, ours, base)
    if not first or not second:
        return {"score": None, "fabricated": False, "rounds": "", "reason": "судья не ответил"}
    s1 = B_SCORE[first["verdict"]]
    s2 = 1 - B_SCORE[second["verdict"]]
    fabricated = bool(first.get("b_fabricated") or second.get("a_fabricated"))
    return {
        "score": 0.0 if fabricated else (s1 + s2) / 2,
        "fabricated": fabricated,
        "rounds": f"{s1}/{s2}",
        "reason": f"{first.get('reason', '')} | {second.get('reason', '')}",
    }


def summary(label, scores):
    match = sum(scores) / len(scores)
    wins = sum(s > 0.5 for s in scores)
    losses = sum(s < 0.5 for s in scores)
    win = wins / (wins + losses) if wins + losses else 0.5
    ties = len(scores) - wins - losses
    return (f"{label:<26} n={len(scores):<3} Match={match:.3f}  Win={win:.3f}  "
            f"Score={0.7 * match + 0.3 * win:.3f}  (+{wins} ={ties} -{losses})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    rows = read_csv(EVAL)
    if args.ids:
        rows = [row for row in rows if row["id"] in args.ids]
    if not rows:
        sys.exit("нет вопросов для оценки")

    assistant = Assistant(KB)
    client = assistant.client
    if not client.available:
        sys.exit("в .env не заданы LLM_BASE_URL и LLM_API_KEY")
    usage = count_tokens(client)
    workers = assistant.s.max_workers

    base = baseline_answers(rows)
    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ours = list(pool.map(lambda row: assistant.answer(parse_dialog(row["question"])).answer, rows))
    print(f"ответы: {len(rows)} вопросов, {time.time() - started:.0f} с, "
          f"токенов {usage['in']} на вход, {usage['out']} на выход", flush=True)
    spent = dict(usage)

    verdicts = [{"score": None, "fabricated": False, "rounds": "", "reason": ""} for _ in rows]
    if not args.no_judge:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            verdicts = list(pool.map(lambda pair: judge(client, pair[0], pair[1], base[pair[0]["id"]]),
                                     zip(rows, ours)))

    report = []
    for row, answer, verdict in zip(rows, ours, verdicts):
        score = "" if verdict["score"] is None else verdict["score"]
        report.append([row["id"], row["type"], score, verdict["rounds"], verdict["fabricated"],
                       len(answer.split()), row["question"], answer, base[row["id"]],
                       row["reference"], verdict["reason"]])
    name = f"eval_report_{args.tag}.csv" if args.tag else "eval_report.csv"
    write_csv(DIST / name, ["id", "type", "score", "rounds", "fabricated", "words", "question",
                            "answer", "baseline", "reference", "judge_reason"], report)

    words = [len(answer.split()) for answer in ours]
    print(f"длина ответа: в среднем {sum(words) / len(words):.0f} слов, максимум {max(words)}")
    print(f"отчет: {DIST / name}")
    if args.no_judge:
        return

    by_type = defaultdict(list)
    for row, verdict in zip(rows, verdicts):
        if verdict["score"] is not None:
            by_type[row["type"]].append(verdict["score"])
    print()
    for kind in sorted(by_type):
        print(summary(kind, by_type[kind]))
    print("-" * 96)
    print(summary("ИТОГО", [s for scores in by_type.values() for s in scores]))

    fabricated = [row["id"] for row, v in zip(rows, verdicts) if v["fabricated"]]
    lost = [f"{row['id']}({v['score']})" for row, v in zip(rows, verdicts)
            if v["score"] is not None and v["score"] < 0.5 and not v["fabricated"]]
    skipped = [row["id"] for row, v in zip(rows, verdicts) if v["score"] is None]
    print(f"\nвыдуманный факт: {', '.join(fabricated) or 'нет'}")
    print(f"проигрыши baseline: {', '.join(lost) or 'нет'}")
    if skipped:
        print(f"судья не оценил: {', '.join(skipped)}")
    print(f"судья: токенов {usage['in'] - spent['in']} на вход, {usage['out'] - spent['out']} на выход")


if __name__ == "__main__":
    main()
