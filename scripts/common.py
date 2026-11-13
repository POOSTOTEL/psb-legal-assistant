"""Общее для скриптов: пути, .env, импорт ядра, подсчет токенов."""

import csv
import sys
import threading
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DIST = ROOT / "dist"
KB = DATA / "knowledge-base.zip"

load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT / "submission"))
sys.stdout.reconfigure(encoding="utf-8")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, header, rows):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(header)
        writer.writerows(rows)


def count_tokens(client):
    """Оборачивает client._post и копит usage из ответов API."""
    usage = {"calls": 0, "in": 0, "out": 0}
    lock = threading.Lock()
    post = client._post

    def wrapper(path, key, payload):
        result = post(path, key, payload)
        stats = result.get("usage") or {}
        with lock:
            usage["calls"] += 1
            usage["in"] += stats.get("prompt_tokens", 0)
            usage["out"] += stats.get("completion_tokens", 0)
        return result

    client._post = wrapper
    return usage
