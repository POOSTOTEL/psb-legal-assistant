import pytest
import io
import zipfile

from la_kb import INJECTION_PLACEHOLDER, POINT_RE, build_chunks, load_documents


def find(assistant, part):
    return next(d for d in assistant.documents if part in d.title)


def test_load(assistant):
    assert len(assistant.documents) == 21
    assert {d.category for d in assistant.documents} == {"законы", "документы компании"}
    titles = [d.title for d in assistant.documents]
    assert any("Северный Склад" in t for t in titles)
    assert any(t.startswith("ТК ст70") for t in titles)


def test_revoked_edition(assistant):
    old = find(assistant, "Регламент согласования договоров ред 2023")
    new = find(assistant, "Регламент согласования договоров ред 2025")
    assert old.status == "утратил силу"
    assert new.status == ""
    assert old.family == new.family


def test_addendum_family(assistant):
    contract = find(assistant, "Договор поставки П-17")
    assert contract.family == find(assistant, "Доп соглашение").family
    assert contract.family != find(assistant, "ПТ-05").family


def test_injection(assistant):
    memo = find(assistant, "Служебная записка")
    assert memo.injection_spans
    safe = memo.safe_text()
    assert "90 календарных дней" not in safe
    assert INJECTION_PLACEHOLDER in safe
    assert "не более 3 (трёх) рабочих дней" in safe
    # в интерфейсе документ показываем как есть
    assert "90 календарных дней" in memo.text


def test_chunks_on_line_borders(assistant):
    for chunk in assistant.chunks:
        text = assistant.docs[chunk.doc_id].text
        assert 0 <= chunk.start < chunk.end <= len(text)
        assert chunk.start == 0 or text[chunk.start - 1] == "\n"
        assert chunk.end == len(text) or text[chunk.end] == "\n"


def test_zip_names_without_utf8_flag(tmp_path):
    # zipfile сам не умеет писать utf-8 имя без флага, поэтому подменяем байты в готовом архиве
    name = "knowledge-base/законы__ТК_ст70_действующая.txt".encode("utf-8")
    stub = b"N" * len(name)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(stub.decode(), "Статья 70. Испытание при приеме на работу\nТекст.")
    path = tmp_path / "kb.zip"
    path.write_bytes(buf.getvalue().replace(stub, name))

    docs = load_documents(path)
    assert docs[0].category == "законы"
    assert docs[0].title == "ТК ст70 действующая"
    assert build_chunks(docs)


def test_law_labels(assistant):
    # фрагмент, который начинается с нового пункта, должен быть подписан этим пунктом
    for chunk in assistant.chunks:
        doc = assistant.docs[chunk.doc_id]
        if not doc.is_law:
            continue
        first_line = doc.text[chunk.start:chunk.end].split("\n")[0]
        match = POINT_RE.match(first_line)
        if match:
            assert f"п. {match.group(1)}" in chunk.label, (doc.title, chunk.label)


def test_truncated_answer():
    from la_config import load_settings
    from la_llm import ApiClient

    full = "По договору аренды арендная плата составляет 450 000 рублей в месяц, включая НДС (п. 3.1), "            "и вносится не позднее 5-го числа текущего месяца (п. 3.2)."

    def reply(content, reason):
        return {"choices": [{"message": {"content": content}, "finish_reason": reason}]}

    client = ApiClient(load_settings())
    limits = []

    def post(path, key, payload, retries=3, timeout=60):
        limits.append(payload["max_tokens"])
        return replies.pop(0)

    client._post = post
    # оборванный ответ запрашиваем еще раз с удвоенным лимитом
    replies = [reply("По действующему Регламенту согласования догов", "length"), reply(full, "stop")]
    assert client.chat([{"role": "user", "content": "?"}]) == full
    assert limits[1] == 2 * limits[0]

    # пустой ответ без обрыва тоже повторяем
    replies = [reply("", "stop"), {"error": "overloaded"}, reply(full, "stop")]
    assert client.chat([{"role": "user", "content": "?"}]) == full

    # если оборваны все попытки, отдаем законченную часть самого длинного ответа
    replies = [reply("", "length"), reply(full + " Коммунальные платежи опла", "length"), reply("", "length")]
    assert client.chat([{"role": "user", "content": "?"}]) == full


def test_drop_unfinished_sentence_keeps_abbreviations():
    from la_llm import drop_unfinished_sentence

    text = "Плата 450 000 рублей (п. 3.1). Неустойка 0,1% (п. 7.2). По ст. 164 НК став"
    assert drop_unfinished_sentence(text) == "Плата 450 000 рублей (п. 3.1). Неустойка 0,1% (п. 7.2)."
    assert drop_unfinished_sentence("Вносится до 5-го числа (п. 3.2).") == "Вносится до 5-го числа (п. 3.2)."


def test_bad_embeddings_fall_back_to_bm25(assistant):
    from la_search import HybridIndex

    class Client:
        def embed(self, texts, batch=32):
            return [0.1] * len(texts)

    index = HybridIndex(assistant.documents, assistant.chunks)
    assert index.build_embeddings(Client(), "model", "http://bad") is False
    assert index.vectors is None


def test_reranker_is_paused_not_switched_off():
    import time

    from la_config import load_settings
    from la_llm import MAX_FAILS, ApiClient, LLMError

    client = ApiClient(load_settings())
    calls = []

    def post(path, key, payload, retries=3, timeout=60):
        calls.append(path)
        raise LLMError("HTTP 503")

    client._post = post
    for _ in range(MAX_FAILS):
        with pytest.raises(LLMError):
            client.rerank("вопрос", ["а", "б"], 2)
    # после нескольких отказов подряд запросы какое-то время не отправляются
    with pytest.raises(LLMError):
        client.rerank("вопрос", ["а", "б"], 2)
    assert len(calls) == MAX_FAILS
    # а потом реранкер пробуют снова
    client.rerank_paused_until = time.time() - 1
    client._post = lambda path, key, payload, retries=3, timeout=60: {"results": [{"index": 1}, {"index": 0}]}
    assert client.rerank("вопрос", ["а", "б"], 2) == [1, 0]
    assert client.failures["rerank"] == MAX_FAILS


def test_bundled_index_is_checked_against_embedder(assistant):
    import numpy as np

    from la_search import HybridIndex

    class Same:
        def embed(self, texts, batch=32):
            return [[1.0, 0.0, 0.0]]

    class Other:
        def embed(self, texts, batch=32):
            return [[0.0, 1.0, 0.0]]

    class Broken:
        def embed(self, texts, batch=32):
            raise RuntimeError("HTTP 503")

    stored = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert HybridIndex.same_model(Same(), "текст", stored)
    assert not HybridIndex.same_model(Other(), "текст", stored)
    assert HybridIndex.same_model(Broken(), "текст", stored)
    assert not HybridIndex.same_model(Broken(), "текст", stored, strict=True)
