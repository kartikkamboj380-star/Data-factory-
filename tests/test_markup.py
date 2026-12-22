"""Documents must keep their structure and code indentation through
extraction (v0.4.0 flattened READMEs and collapsed indentation to one space,
which silently breaks Python examples)."""

from __future__ import annotations

import json

from datafactory.discovery.base import RawItem
from datafactory.extract import extract_records_from_raw
from datafactory.extract.chunking import Block, split_blocks
from datafactory.extract.html_extract import extract_main_content
from datafactory.extract.markup import clean_markdown, rst_labels, rst_to_markdown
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


def test_unresolved_references_name_their_target():
    out = rst_to_markdown(
        "Intro\n-----\n\nSee the :ref:`old-string-formatting` section, "
        ":ref:`tut-match` and :doc:`/howto/logging-cookbook`.\n"
        "The :ref:`the-tutorial` covers it.\n")
    assert 'See the "old string formatting" section, "match"' in out
    assert 'and "logging cookbook".' in out
    assert 'The "the tutorial" covers it.' in out
    assert "relevant section" not in out


def test_html_pre_blocks_become_fences_with_their_code():
    out = clean_markdown(
        "## The `global` statement {#global-statement}\n\n"
        '<pre><code class="lang-python">if x &lt; 1:\n    <b>run</b>(x)'
        "</code></pre>\n\nOutput:\n\n<pre><code>1</code></pre>\n\n"
        "<pre></pre>\n")
    assert out.startswith("## The `global` statement\n")
    assert "```python\nif x < 1:\n    run(x)\n```" in out
    assert "Output:\n\n```\n1\n```" in out
    assert "<" not in out.replace("x < 1", "")


def test_citations_line_blocks_and_simple_tables():
    out = rst_to_markdown(
        "Title\n=====\n\n| |ci| |docs|\n|\n\n.. |ci| image:: a.svg\n"
        ".. |docs| image:: b.svg\n\nThe solvers are introduced in [1]_, the"
        " rest in [#]_.\n\n=====  ==========\nName   Meaning\n=====  ==========\n"
        "a      first\n       letter\nb|c    ``x|y``\n=====  ==========\n\n"
        "After.\n")
    assert "introduced in [1], the rest in." in out
    assert not any(line.strip() == "|" for line in out.split("\n"))
    assert ("| Name | Meaning |\n| --- | --- |\n| a | first letter |\n"
            "| b\\|c | `x\\|y` |\n\nAfter.") in out
    assert "=====" not in out and "svg" not in out


def test_pypi_summary_is_not_repeated_and_rst_links_are_converted():
    description = ("**Totals** adds positive numbers.\r\n\r\nSee `the guide "
                   "<https://example.org/g>`_ for the details of how it works "
                   "with large inputs and generators.\r\n")
    payload = json.dumps({"info": {
        "name": "totals", "summary": "Totals adds positive numbers",
        "description": description, "description_content_type": "text/plain"}})
    [rec] = extract_records_from_raw(_item(payload, "application/json"))
    assert rec.text.count("adds positive numbers") == 1
    assert "[the guide](https://example.org/g)" in rec.text
    assert "\r" not in rec.text and ">`_" not in rec.text


def test_api_directives_keep_signatures_fields_and_notes():
    out = rst_to_markdown(
        "array --- Efficient arrays\n==========================\n\n"
        ".. class:: FTP(host='', \\\n           timeout=None)\n\n"
        "   Return a new instance.\n\n"
        "   :param str host:\n      The hostname.\n"
        "   :raises OSError: on failure\n\n"
        "   .. versionchanged:: 3.9 Added *timeout*.\n\n"
        ".. method:: get(key)\n            get(key, default)\n\n"
        "   Return the value.\n\n.. note:: Note that order matters.\n")
    assert out.startswith("# array — Efficient arrays")
    assert "`class FTP(host='', timeout=None)`" in out
    assert "- `host` (str):\n   The hostname." in out
    assert "- Raises `OSError`: on failure" in out
    assert "Changed in version 3.9. Added *timeout*." in out
    assert "`get(key)`\n`get(key, default)`\n\nReturn the value." in out
    assert "Note that order matters." in out and "Note: Note" not in out


def test_list_and_grid_tables_become_markdown_tables():
    out = rst_to_markdown(
        ".. list-table::\n   :header-rows: 1\n\n"
        "   * * feature\n     * in\n   * * .. data:: nested\n     * 2.2\n\n"
        "+------+---------+\n| Type | Meaning |\n+======+=========+\n"
        "| a    | first   |\n|      | letter  |\n+------+---------+\n"
        "| spans both     |\n+------+---------+\n")
    assert "| feature | in |\n| --- | --- |\n| nested | 2.2 |" in out
    assert ("| Type | Meaning |\n| --- | --- |\n| a | first letter |\n"
            "| spans both |  |") in out
    assert "+--" not in out and "::" not in out


def test_kramdown_attribute_lines_are_removed():
    out = clean_markdown("# Guide\n\n* TOC\n{:toc}\n\n## One {#one}\n\n"
                         "Text.\n{: .note}\n")
    assert "TOC" not in out and "{" not in out and "## One" in out


def test_splits_keep_signatures_and_table_headers():
    rows = "".join(f"| key {i} | value number {i} |\n" for i in range(60))
    table = "| Key | Value |\n| --- | --- |\n" + rows.rstrip()
    [first, *rest] = split_blocks(
        [Block("prose", "word " * 60), Block("prose", "`get(key)`"),
         Block("prose", "Return the value stored for the key. " * 8)], 500)
    assert [b.text for b in first] == ["word " * 60]
    assert rest[0][0].text == "`get(key)`"
    parts = [group[0].text for group in split_blocks(
        [Block("prose", table)], 400)]
    assert len(parts) > 2
    assert all(p.startswith("| Key | Value |\n| --- | --- |\n| key ")
               for p in parts)
    assert sum(p.count("| key ") for p in parts) == 60


def test_references_never_eat_identifier_underscores():
    out = rst_to_markdown(
        "``Ten`` is a descriptor whose ``__get__`` returns the object's "
        "``__annotations__``; see `PEP 8`_ and `the docs`__.\n")
    assert "`Ten` is a descriptor whose `__get__` returns" in out
    assert "`__annotations__`; see PEP 8 and the docs." in out


def test_back_to_top_links_are_removed():
    out = clean_markdown("Text.\n\n**[⬆ back to top](#table-of-contents)**\n"
                         "\nPlace the list back to top up the stack.\n")
    assert "⬆" not in out and "Place the list back to top up" in out


def test_roles_at_line_start_and_bibtex_blocks():
    out = rst_to_markdown(
        "Names declared with\n:keyword:`global` are module names.\n\n"
        "Cite it as::\n\n   @article{key,\n     author = {A. Author},\n   }\n")
    assert "`global` are module names" in out and "- :" not in out
    assert "```bibtex" in out and "```python" not in out


def test_option_and_repeated_signature_directives():
    out = rst_to_markdown(
        "The following options are understood:\n\n.. option:: -n N\n\n"
        "   How many times to execute the statement.\n\n"
        ".. function:: shake_128(data)\n.. function:: shake_256(data)\n\n"
        "These provide variable length digests.\n")
    assert "`-n N`" in out and "How many times" in out
    assert "`shake_128(data)`" in out and "`shake_256(data)`" in out
    assert ".. function" not in out


def test_substitutions_defined_over_several_lines():
    out = rst_to_markdown(
        ".. |flag_r| replace::\n   Open the existing database\n   for reading.\n\n"
        "* ``'r'``: |flag_r|\n")
    assert "`'r'`: Open the existing database for reading." in out


def test_headerless_tables_do_not_promote_a_data_row():
    out = rst_to_markdown(
        "======  ======\nfoo     bar\n======  ======\n\n"
        "+-----+-----+\n| a   | b   |\n+-----+-----+\n| c   | d   |\n"
        "+-----+-----+\n\n"
        ".. list-table::\n\n   * * a\n     * b\n\n   * * c\n     * d\n")
    assert "|  |  |\n| --- | --- |\n| foo | bar |" in out
    assert "|  |  |\n| --- | --- |\n| a | b |\n| c | d |" in out
    assert out.count("|  |  |") == 3


def test_hyperlink_targets_resolve_bare_and_backticked_references():
    out = rst_to_markdown(
        "See the documentation_ and `numpy`_ for details; the "
        "mangle_from_ method stays.\n\n"
        ".. _documentation: https://example.org/docs\n"
        ".. _numpy: https://numpy.org\n")
    assert "[documentation](https://example.org/docs)" in out
    assert "[numpy](https://numpy.org)" in out
    assert "mangle_from_ method stays" in out


def test_directive_signatures_inside_table_cells_lose_the_marker():
    page = chr(10).join([
        "+----------------+--------+",
        "| Name           | Meaning|",
        "+================+========+",
        "| .. data:: NUL  | nothing|",
        "+----------------+--------+",
        ""])
    out = rst_to_markdown(page)
    assert "| NUL | nothing |" in out
    assert ".. data::" not in out
