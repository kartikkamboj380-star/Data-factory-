"""Natural-language labels: a labelled sample set and the pipeline wiring.

The samples are original sentences written for this test.  A larger
measurement on third-party sentences is recorded in the quality report.
"""

from __future__ import annotations

import json

import pytest

from datafactory.clean import CleanPipeline
from datafactory.clean.quality_checks import CheckResult, check_language
from datafactory.config import QualityConfig
from datafactory.discovery.base import RawItem
from datafactory.extract import extract_records_from_raw
from datafactory.quality.language import detect_language
from datafactory.storage.chunkstore import DedupIndex

SAMPLES = [
    ("en", ("A list comprehension builds a new list from an existing one. It "
           "is often easier to read than a loop with an append call.")),
    ("en", ("You can use the with statement to make sure that a file is "
           "closed when you are done with it.")),
    ("en", "How do I reverse a list without changing the original one?"),
    ("hi", "पायथन में सूची एक क्रमबद्ध संग्रह है। आप इसमें नए तत्व जोड़ सकते हैं।"),
    ("hi", ("इस ट्यूटोरियल में हम Python के list और dictionary का उपयोग करना "
           "सीखेंगे।")),
    ("hi", ("फ़ाइल को पढ़ने के लिए open फ़ंक्शन का प्रयोग करें और बाद में उसे बंद "
           "करें।")),
    ("bn", ("পাইথনে তালিকা একটি ক্রমানুসারে সাজানো সংগ্রহ। আপনি এতে নতুন উপাদান "
           "যোগ করতে পারেন।")),
    ("bn", "এই পাঠে আমরা ফাংশন কীভাবে লিখতে হয় তা শিখব।"),
    ("es", ("Una lista es una colección ordenada de elementos que se puede "
           "modificar después de crearla.")),
    ("es", ("En este tutorial vamos a aprender cómo leer un archivo y contar "
           "las palabras que contiene.")),
    ("es", ("¿Cómo puedo ordenar un diccionario por sus valores sin usar una "
           "biblioteca externa?")),
    ("ja", "リストは順序を持つコレクションです。要素を追加したり削除したりできます。"),
    ("ja", "このチュートリアルではPythonの関数の書き方を学びます。"),
    ("ko", "리스트는 순서가 있는 컬렉션이며 요소를 추가하거나 삭제할 수 있습니다."),
    ("ko", "이 튜토리얼에서는 파이썬 함수를 작성하는 방법을 배웁니다."),
    ("zh", "列表是一个有序的集合，可以随时添加和删除其中的元素。"),
    ("fr", ("Une liste est une collection ordonnée que vous pouvez modifier "
           "après sa création dans le programme.")),
    ("de", ("Eine Liste ist eine geordnete Sammlung, die nach der Erstellung "
           "noch geändert werden kann.")),
    ("pt", ("Uma lista é uma coleção ordenada que você pode modificar depois "
           "de criar no seu programa.")),
    ("it", ("Una lista è una raccolta ordinata che si può modificare anche "
           "dopo la sua creazione nel programma.")),
    ("ru", ("Список это упорядоченная коллекция, которую можно изменять после "
           "создания.")),
    ("ar", "القائمة هي مجموعة مرتبة من العناصر التي يمكن تعديلها في أي وقت."),
    ("ur", "فہرست ایک ترتیب وار مجموعہ ہے جس میں آپ نئے عناصر شامل کر سکتے ہیں۔"),
    ("fa", "فهرست یک مجموعه مرتب است که می‌توان آن را پس از ساخت تغییر داد."),
    ("ta", "பட்டியல் என்பது வரிசைப்படுத்தப்பட்ட ஒரு தொகுப்பு ஆகும்."),
    ("mr", "पायथनमध्ये सूची ही क्रमाने लावलेली माहिती आहे आणि ती बदलता येते."),
]


@pytest.mark.parametrize("expected,text", SAMPLES)
def test_labelled_samples(expected, text):
    lang, confidence = detect_language(text)
    assert lang == expected
    assert 0.5 <= confidence <= 1.0


@pytest.mark.parametrize("text", [
    "```python\nfor i in range(10):\n    print(i)\n```",
    "https://example.org/a/b/c 42 3.14 ---",
    "",
])
def test_text_without_prose_gets_no_language(text):
    assert detect_language(text) == ("", 0.0)


@pytest.mark.parametrize("text", [
    "numpy pandas requests flask django pytest mypy ruff",
    "getValue setValue toString hashCode equals compareTo iterator",
])
def test_weak_evidence_is_unknown_not_guessed(text):
    assert detect_language(text)[0] == "unknown"


def test_code_does_not_change_the_language_of_the_prose():
    text = ("Para sumar los elementos de una lista se puede usar la función "
            "sum, que es más rápida que un bucle.\n\n```python\n"
            "# the total of the items is the sum of all of them\n"
            "total = sum(items)\n```")
    assert detect_language(text)[0] == "es"


def _extract(body: str, content_type: str = "text/markdown", **meta):
    item = RawItem(url="https://github.com/o/r", provider="github",
                   content_type=content_type, body=body.encode(), meta=meta)
    return extract_records_from_raw(item)


TUTORIAL = ("# Reading files\n\nUse the open function to read a text file. "
            "The with statement closes the file for you when the block ends, "
            "so you do not have to do it yourself.\n\nWhen the file is large "
            "you should read it line by line instead of all at once.\n")


def _run(tmp_path, records, **kwargs):
    pipeline = CleanPipeline(QualityConfig(),
                             DedupIndex(tmp_path / "d.db"), **kwargs)
    return pipeline.process(records)


def test_repository_programming_language_is_not_the_text_language(tmp_path):
    # a README opening with HTML used to be labelled with the repo's language
    [rec] = _extract('<p align="center"><b>Reader</b></p>\n\n' + TUTORIAL,
                     language="Java")
    assert rec.language == ""
    assert rec.extraction["repo_language"] == "Java"
    kept = _run(tmp_path, [rec]).kept
    assert kept and {r.language for r in kept} == {"en"}
    assert rec.checks["language_evidence"]["confidence"] >= 0.5


def test_registry_records_get_a_language(tmp_path):
    payload = json.dumps({"info": {"name": "reader", "summary": "Read files.",
                                   "description": TUTORIAL,
                                   "description_content_type": "text/markdown"}})
    out = _run(tmp_path, _extract(payload, "application/json"))
    assert out.kept and {r.language for r in out.kept} == {"en"}


def test_requested_language_rejects_confident_mismatches(tmp_path):
    out = _run(tmp_path, _extract(TUTORIAL), natural_languages=["es"])
    assert not out.kept
    assert out.rejected[0][1] == ["natural_language_mismatch"]
    assert _run(tmp_path, _extract(TUTORIAL), natural_languages=["en-GB"]).kept


@pytest.mark.parametrize("allowed,text,ok", [
    (["devanagari"], SAMPLES[3][1], True),
    (["devanagari"], SAMPLES[0][1], False),
    (["bengali"], SAMPLES[6][1], True),
    (["hangul"], SAMPLES[13][1], True),
    (["latin"], SAMPLES[13][1], False),
    (["ja"], SAMPLES[11][1], True),
    (["cjk"], SAMPLES[0][1], False),
])
def test_script_gate(allowed, text, ok):
    assert check_language(text, allowed, CheckResult()).ok is ok
