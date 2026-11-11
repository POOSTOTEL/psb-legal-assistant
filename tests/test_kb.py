import io
import zipfile

from la_kb import INJECTION_PLACEHOLDER, build_chunks, load_documents


def test_all_documents_loaded(assistant):
    assert len(assistant.documents) == 21
    categories = {doc.category for doc in assistant.documents}
    assert categories == {"законы", "документы компании"}


def test_titles_are_readable(assistant):
    titles = [doc.title for doc in assistant.documents]
    assert any("Северный Склад" in t for t in titles)      # «й» собрана в NFC
    assert any(t.startswith("ТК ст70") for t in titles)


def test_revoked_edition_is_marked(assistant):
    by_title = {doc.title: doc for doc in assistant.documents}
    old = next(d for t, d in by_title.items() if "2023" in t and "Регламент" in t)
    new = next(d for t, d in by_title.items() if "2025" in t and "Регламент" in t)
    assert old.status == "утратил силу"
    assert new.status == ""
    assert old.family == new.family                        # редакции связаны


def test_contract_family_links_addendum(assistant):
    contract = next(d for d in assistant.documents if d.title.startswith("Договор поставки П-17"))
    addendum = next(d for d in assistant.documents if d.title.startswith("Доп соглашение"))
    other = next(d for d in assistant.documents if "ПТ-05" in d.title)
    assert contract.family == addendum.family
    assert contract.family != other.family


def test_prompt_injection_is_removed_from_model_context(assistant):
    memo = next(d for d in assistant.documents if "Служебная записка" in d.title)
    assert memo.injection_spans, "строка с инструкцией для ИИ должна быть найдена"
    safe = memo.safe_text()
    assert "90 календарных дней" not in safe
    assert INJECTION_PLACEHOLDER in safe
    assert "не более 3 (трёх) рабочих дней" in safe        # настоящие положения на месте
    assert "90 календарных дней" in memo.text              # в интерфейсе документ показывается как есть


def test_chunks_cover_text_without_breaking_lines(assistant):
    for chunk in assistant.chunks:
        doc = assistant.docs[chunk.doc_id]
        assert 0 <= chunk.start < chunk.end <= len(doc.text)
        assert chunk.start == 0 or doc.text[chunk.start - 1] == "\n"
        assert chunk.end == len(doc.text) or doc.text[chunk.end] == "\n"


def test_zip_with_legacy_filename_encoding(tmp_path):
    """На платформе имена в архиве записаны в UTF-8 без флага ZIP — как в исходном архиве."""
    path = tmp_path / "kb.zip"
    real_name = "knowledge-base/законы__ТК_ст70_действующая.txt".encode("utf-8")
    placeholder = b"N" * len(real_name)        # zipfile сам не умеет писать UTF-8 без флага
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(placeholder.decode("ascii"), "Статья 70. Испытание при приеме на работу\nТекст.")
    path.write_bytes(buffer.getvalue().replace(placeholder, real_name))
    docs = load_documents(path)
    assert docs[0].category == "законы"
    assert docs[0].title == "ТК ст70 действующая"
    assert build_chunks(docs, 1400, 600)
