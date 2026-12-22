"""Teaching datasets: what counts as code, and what READMEs contribute."""

import pytest

from datafactory.extract.chunking import is_boilerplate_path, split_sections
from datafactory.extract.structuring import (is_program_code, shows_code,
                                             structure_records)
from datafactory.records import Record


def _doc(text, provider="github"):
    rec = Record(record_type="document", text=text, source_provider=provider,
                 source_url="https://github.com/o/r", source_id="o/r",
                 license="MIT", content_type="markdown")
    rec.finalize()
    return rec


@pytest.mark.parametrize("lang, code", [
    ("python", "import os"),
    ("", "parrot(voltage=1000000, action='VOOOOOM')   # 2 keyword args"),
    ("", ">>> squares = [x * x for x in range(3)]\n>>> squares\n[0, 1, 4]"),
    ("console", "$ python prog.py 4 2\n16"),
    ("", "(1, 2, 3)  < (1, 2, 4)"),
])
def test_program_code(lang, code):
    assert is_program_code(lang, code)


@pytest.mark.parametrize("lang, code", [
    ("text", "DEBUG:root:This message should appear"),
    ("none", "import os"),
    ("", "Week 1: basics (Day 1-7)\n  → Python → KNN → SVM"),
    ("", "project/\n├── lessons/      start here\n└── README.md"),
    ("", "2025-07-09 06:47:33,783 DEBUG     fool me once ..."),
    ("", "Username    Password\n--------    --------\nadmin       secret"),
])
def test_output_logs_and_diagrams_are_not_code(lang, code):
    assert not is_program_code(lang, code)


def test_printed_output_stays_with_its_example():
    text = """## Counting words

Use a counter to tally the words in a sentence:

```python
from collections import Counter
words = "to be or not to be".split()
print(Counter(words).most_common(2))
```

```text
[('to', 2), ('be', 2)]
```

The two most frequent words come first, in the order they appeared.
"""
    [rec] = structure_records(_doc(text, "reference"), teaching=True)
    assert rec.record_type == "coding_qa"
    assert rec.fields["explanation"].startswith("Output:\n\n```text\n[('to'")
    assert "most frequent" in rec.fields["explanation"]
    assert "[('to'" not in rec.fields["code"]


def test_a_diagram_is_not_a_code_record():
    text = """## Roadmap

The course is organised in the following order, one stage per week:

```
basics      -->  data structures  -->  modules
(week 1)         (week 2)              (week 3)
```
"""
    records = structure_records(_doc(text, "reference"), teaching=True)
    assert [r.record_type for r in records] == ["docs_chunk"]


README = """# tool

This package is the best way to manage things. Get your copy today!

## Features

- Very fast and simple, with a friendly interface for every user
- Works everywhere, with no configuration required at all

## Install

```bash
pip install tool
cd project && tool init
```

## Reading a file

Open the file with a context manager so it is closed even after errors:

```python
with open("data.txt", encoding="utf-8") as handle:
    for line in handle:
        print(line.rstrip())
```

## Other

```python
import tool
tool.run(verbose=True)
tool.stop()
```
"""


def test_readmes_contribute_only_code_examples_with_context():
    rec = _doc(README)
    records = structure_records(rec, teaching=True, example_language="python")
    assert [(r.record_type, r.subtopic) for r in records] == [
        ("coding_qa", "Reading a file")]
    assert rec.checks["dropped_sections"]["readme_without_code"] >= 1


def test_curated_sources_keep_their_prose():
    records = structure_records(_doc(README, "reference"), teaching=True,
                                example_language="python")
    assert any("Very fast" in r.text for r in records)


def test_without_a_programming_topic_readme_prose_is_kept():
    records = structure_records(_doc(README), teaching=True)
    assert any("Very fast" in r.text for r in records)


def test_readme_without_any_example_contributes_nothing():
    rec = _doc("A library that makes everything easier. " * 10, "pypi")
    assert structure_records(rec, teaching=True,
                             example_language="python") == []
    assert rec.checks["dropped_sections"] == {"readme_without_code": 1}


def test_shows_code_needs_the_topic_language():
    js = "```js\nconst total = values.reduce((a, b) => a + b, 0);\n```"
    py = "```\ntotal = sum(values) / max(1, len(values))\n```"
    assert shows_code(py, "python") and shows_code(py)
    assert not shows_code(js, "python")
    assert shows_code(js, "javascript")
    assert not shows_code("```bash\npip install some-package\n```", "python")


@pytest.mark.parametrize("path, boilerplate", [
    (("tool", "0.1.0 (2016-12-30)"), True),
    (("tool", "[2.0] - 2021-01-02"), True),
    (("tool", "v3.1.4"), True),
    (("tool", "Revision History and Acknowledgements"), True),
    (("References",), True),
    (("Python 3.12 features",), False),
    (("Sorting",), False),
])
def test_changelog_and_reference_sections(path, boilerplate):
    assert is_boilerplate_path(path) is boilerplate


def test_section_numbers_are_not_part_of_headings():
    sections = split_sections("## 2.2 Imports\n\nA.\n\n### 2.2.1 Definition"
                              "\n\nB.\n\n## 3 ways to loop\n\nC.\n")
    assert [s.heading for s in sections if s.heading] == [
        "Imports", "Definition", "3 ways to loop"]


@pytest.mark.parametrize("second, records", [
    ("greet('Ada', punctuation='?')\ngreet('Grace', punctuation='!')\n"
     "greet('Barbara Liskov')", 1),
    ("total = sum(range(10))\nquotient, rest = divmod(total, 7)\n"
     "print(total, quotient, rest)", 2),
])
def test_examples_that_need_an_earlier_definition_stay_together(second,
                                                                records):
    text = f"""## Default arguments

A function can give parameters default values, used when omitted:

```python
def greet(name, punctuation="."):
    # greet someone by name
    print(f"Hello {{name}}{{punctuation}}")
```

It can then be called in several ways, mixing positions and keywords:

```python
{second}
```
"""
    out = structure_records(_doc(text, "reference"), teaching=True)
    assert len(out) == records
    if records == 1:
        assert "def greet" in out[0].text and "Grace" in out[0].text


def test_short_snippets_between_examples_are_not_lost():
    text = """## Sets

Build a set from any iterable to remove duplicate values from it:

```python
letters = set("mississippi")
print(sorted(letters))
```

An empty set needs the constructor, because braces make a dictionary.
The literal form below creates an empty dictionary instead, which is a
common source of confusion for people new to the language:

```python
empty = {}
```

Sets support the usual operations of union and intersection:

```python
odd, small = {1, 3, 5}, {1, 2, 3}
print(odd & small, odd | small)
```
"""
    out = structure_records(_doc(text, "reference"), teaching=True)
    assert any("empty = {}" in r.text for r in out)


def test_contrasting_examples_stay_together():
    text = """## Names

Use names that a reader can pronounce and search for in the code base:

**Bad:**

```python
import datetime
ymdstr = datetime.date.today().strftime("%y-%m-%d")
print(ymdstr)
```

**Good:**

```python
import datetime
current_date: str = datetime.date.today().strftime("%y-%m-%d")
print(current_date)
```
"""
    [rec] = structure_records(_doc(text, "reference"), teaching=True)
    assert rec.record_type == "docs_chunk"
    assert "**Bad:**" in rec.text and "**Good:**" in rec.text


def test_terminal_sessions_are_output_not_examples():
    text = """## Running the script

Save the program and run it to see the reported result of the sum:

```python
import sys
numbers = [int(arg) for arg in sys.argv[1:]]
print(sum(numbers))
```

```console
$ python add.py 1 2 3
6
```

Then try other inputs.
"""
    [rec] = structure_records(_doc(text, "reference"), teaching=True)
    assert rec.record_type == "coding_qa"
    assert "Output:\n\n```console\n$ python add.py" in rec.fields["explanation"]


@pytest.mark.parametrize("code, kept", [
    ('print "Accuracy: %f" % score\nfor x in items:\n    print x', 0),
    ('print("Accuracy:", score)\nfor x in items:\n    print(x)', 1),
])
def test_python_2_readme_examples_are_dropped(code, kept):
    text = f"""## Evaluate the model

Report the accuracy and then every item that was classified wrongly:

```python
{code}
```
"""
    out = structure_records(_doc(text), teaching=True,
                            example_language="python")
    assert len(out) == kept
