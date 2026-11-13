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

    replies = [
        {"choices": [{"message": {"content": "Да, договор можно подписать без"}, "finish_reason": "length"}]},
        {"choices": [{"message": {"content": "Да. Договор можно подписать."}, "finish_reason": "stop"}]},
    ]
    client = ApiClient(load_settings())
    client._post = lambda path, key, payload: replies.pop(0)
    # непустой оборванный ответ не перезапрашиваем, только срезаем незаконченное предложение
    replies[0]["choices"][0]["message"]["content"] = "Да. Договор можно подписать без"
    assert client.chat([{"role": "user", "content": "?"}]) == "Да."
    assert len(replies) == 1


def test_bad_embeddings_fall_back_to_bm25(assistant):
    from la_search import HybridIndex

    class Client:
        def embed(self, texts, batch=32):
            return [0.1] * len(texts)

    index = HybridIndex(assistant.documents, assistant.chunks)
    assert index.build_embeddings(Client(), "model", "http://bad") is False
    assert index.vectors is None
