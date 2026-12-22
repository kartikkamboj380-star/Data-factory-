"""Documents must keep their structure and code indentation through
extraction (v0.4.0 flattened READMEs and collapsed indentation to one space,
which silently breaks Python examples)."""

from __future__ import annotations

import json

from datafactory.discovery.base import RawItem
from datafactory.extract import extract_records_from_raw
from datafactory.extract.html_extract import extract_main_content
from datafactory.extract.markup import (clean_markdown, rst_labels,
                                        rst_to_markdown)
from datafactory.quality.content_analysis import trim_incomplete

CODE = ("def total(items):\n"
        "    result = 0\n"
        "    for item in items:\n"
        "        if item > 0:\n"
        "            result += item\n"
        "    return result")


def _item(body: str, content_type: str, **meta) -> RawItem:
    return RawItem(url="https://example.org/doc", provider="local",
                   content_type=content_type, body=body.encode(), meta=meta)


README = f"""<p align="center">
  <img src="https://example.org/logo.png" alt="logo">
</p>
<h1 align="center">Totals</h1>

[![CI](https://img.shields.io/badge/ci-passing.svg)](https://ci.example.org)
![coverage](https://img.shields.io/badge/cov-99.svg)
<!-- internal note -->

## Summing positive numbers

Use `total` to add the positive values in a list &amp; ignore the rest.
The type List<int> stays as written.

```python
{CODE}
```

See <a href="https://example.org/guide">the guide</a> for details.
"""


def test_markdown_readme_keeps_structure_and_indentation():
    [rec] = extract_records_from_raw(_item(README, "text/markdown"))
    assert CODE in rec.text
    assert "# Totals" in rec.text and "## Summing positive numbers" in rec.text
    assert "[the guide](https://example.org/guide)" in rec.text
    assert "List<int>" in rec.text and "& ignore the rest" in rec.text
    for noise in ("<p", "<img", "<h1", "shields.io", "internal note", "&amp;"):
        assert noise not in rec.text


def test_pypi_markdown_description_is_not_parsed_as_html():
    payload = json.dumps({"info": {
        "name": "totals", "summary": "Add positive numbers.",
        "description": README, "description_content_type": "text/markdown"}})
    [rec] = extract_records_from_raw(_item(payload, "application/json"))
    assert CODE in rec.text
    assert "## Summing positive numbers" in rec.text
    assert "<" not in rec.text.replace("List<int>", "")


def test_rst_description_becomes_markdown_with_intact_code():
    rst = ("Totals\n======\n\n.. image:: https://example.org/badge.svg\n\n"
           "Usage\n-----\n\nCall :func:`total` with a ``list``::\n\n"
           + "".join(f"    {ln}\n" for ln in CODE.split("\n"))
           + "\n.. code-block:: python\n   :linenos:\n\n"
           + "".join(f"   {ln}\n" for ln in CODE.split("\n"))
           + "\nSee `the guide <https://example.org/guide>`_.\n")
    out = rst_to_markdown(rst)
    assert out.startswith("# Totals") and "## Usage" in out
    assert out.count(CODE) == 2 and "```python" in out
    assert "Call `total` with a `list`:" in out
    assert "[the guide](https://example.org/guide)" in out
    assert "badge.svg" not in out and ".. " not in out

    payload = json.dumps({"name": "totals", "description": rst,
                          "description_content_type": "",
                          "requires_python": ">=3.9"})
    [rec] = extract_records_from_raw(_item(payload, "application/json"))
    assert CODE in rec.text and ".. code-block" not in rec.text


def test_cleaning_never_edits_fenced_code():
    block = "```html\n<p align=\"center\">\n\n\n\n![x](y.svg)\n</p>\n```"
    assert block in clean_markdown(f"Some markup:\n\n{block}\n")


def test_html_code_keeps_indentation_also_inside_lists():
    html = ("<html><body><article><h2>Totals</h2>"
            "<p>Add the positive values of a list in a loop, then return the "
            "accumulated result to the caller of the function.</p>"
            f"<pre><code class=\"language-python\">{CODE.replace('>', '&gt;')}"
            "</code></pre><ul><li>Second variant:<pre><code>"
            f"{CODE.replace('>', '&gt;')}</code></pre></li></ul>"
            "</article></body></html>")
    text = extract_main_content(html).text
    assert text.count(CODE) == 2
    assert all(ln == ln.lstrip() for ln in text.split("\n")
               if ln.lstrip().startswith("```"))


def test_trimming_keeps_the_layout():
    body = ("# Totals\n\nAdd the positive numbers in a list.\n\n"
            f"```python\n{CODE}\n```\n\n- one item\n- another item\n\n"
            + "The loop visits every element exactly once. " * 3)
    trimmed, actions = trim_incomplete(body + "and then it")
    assert "trimmed_partial_trailing_sentence" in actions
    assert trimmed == body.strip()


def test_plain_text_starting_with_a_bracket_is_not_dropped_as_bad_json():
    text = "[notes] " + "Lists are ordered and mutable collections. " * 4
    [rec] = extract_records_from_raw(_item(text, "text/plain"))
    assert rec.text == text.strip()


def test_rst_references_and_roles_read_as_text():
    other = (".. _tut-match:\n\nmatch Statements\n================\n\nBody.\n")
    page = ("Intro\n-----\n\nSee :ref:`tut-match` and "
            ":ref:`the details <tut-match>`, :mod:`asyncio`,\n"
            ":func:`~os.path.join`, :class:`!Foo` and :pep:`8`.\n")
    out = rst_to_markdown(page, rst_labels(other))
    assert 'See "match Statements" and the details, `asyncio`,' in out
    assert "`join`, `Foo` and PEP 8." in out


def test_rst_directives_substitutions_and_list_code():
    page = ("Usage\n=====\n\n:Author: Someone\n\n.. note::\n\n"
            "   Keep it small.\n\n.. index:: single: thing\n\n"
            ".. topic:: Abstract\n\n   Summary text.\n\n"
            "- A list item with an example::\n\n     x = 1\n\n"
            "|Badge| NumPy >= |V|.\n\n"
            ".. |Badge| image:: https://example.org/b.svg\n"
            ".. |V| replace:: 1.2\n")
    out = rst_to_markdown(page)
    assert "Keep it small." in out and "Summary text." in out
    assert "```python\nx = 1\n```" in out
    assert "NumPy >= 1.2." in out
    for noise in ("Author", "index::", "single:", "|Badge|", "|V|", "b.svg"):
        assert noise not in out


def test_overlined_titles_keep_their_text():
    page = ("**********************\n  Programming Guide\n"
            "**********************\n\nWhat is it?\n===========\n\nText.\n")
    out = rst_to_markdown(page)
    assert out.startswith("# Programming Guide")
    assert "## What is it?" in out and "***" not in out


def test_empty_links_are_removed():
    out = clean_markdown("See [](https://x.org) the <a href='u'></a>guide.\n")
    assert "](" not in out and "guide" in out


def test_transitions_auto_numbers_and_build_substitutions():
    page = ("Intro\n=====\n\nBefore.\n\n----\n\n#. First\n#. Second\n\n"
            "Run |python_bin| here.\n\n===============\n\nAfter.\n")
    out = rst_to_markdown(page, substitutions={"python_bin": "`python3`"})
    assert "----" not in out and "====" not in out
    assert "1. First\n1. Second" in out
    assert "Run `python3` here." in out
