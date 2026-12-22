"""License recognition is strict: unknown stays unknown, choices stay choices."""

from __future__ import annotations

import pytest

from datafactory.licensing import license_family, normalize_license


@pytest.mark.parametrize("raw,spdx", [
    ("MIT", "MIT"),
    ("MIT License", "MIT"),
    ("License :: OSI Approved :: MIT License", "MIT"),
    ("Apache Software License", "Apache-2.0"),
    ("New BSD License", "BSD-3-Clause"),
    ("GPLv3", "GPL-3.0-only"),
    ("GPL v3", "GPL-3.0-only"),
    ("GPLv3+", "GPL-3.0-or-later"),
    ("GNU Lesser General Public License v3 or later (LGPLv3+)",
     "LGPL-3.0-or-later"),
    ("Mozilla Public License 2.0 (MPL 2.0)", "MPL-2.0"),
    ("CC0 1.0 Universal (CC0 1.0) Public Domain Dedication", "CC0-1.0"),
    ("Boost Software License 1.0 (BSL-1.0)", "BSL-1.0"),
    ("MIT OR Apache-2.0", "MIT OR Apache-2.0"),
    ("GPL-2.0-only AND MIT", "GPL-2.0-only AND MIT"),
])
def test_recognised_names(raw, spdx):
    assert normalize_license(raw) == spdx


@pytest.mark.parametrize("raw", [
    "", "UNKNOWN", "NOASSERTION", "Proprietary", "Other/Proprietary License",
    "See LICENSE file", "Copyright (c) 2020 John Doe", "Public Domain",
    "GPL",                          # which version?
    "MIT OR some custom terms",     # one part unrecognised
])
def test_unrecognised_stays_unknown(raw):
    assert normalize_license(raw) == ""


def test_license_text_is_detected():
    text = ("Copyright (c) 2024 Someone\n\nPermission is hereby granted, "
            "free of charge, to any person obtaining a copy of this software "
            "and associated documentation files (the \"Software\"), to deal")
    assert normalize_license(text) == "MIT"


@pytest.mark.parametrize("spdx,family", [
    ("MIT", "permissive"),
    ("CC0-1.0", "public-domain"),
    ("GPL-3.0-only", "copyleft"),
    ("CC-BY-SA-4.0", "copyleft"),             # share-alike
    ("CC-BY-4.0", "permissive"),
    ("CC-BY-NC-SA-4.0", "non-commercial"),
    ("CC-BY-NC-4.0", "non-commercial"),
    ("", "unknown"),
    ("GPL-2.0-only OR MIT", "permissive"),    # the user may pick MIT
    ("GPL-2.0-only AND MIT", "copyleft"),     # both apply
])
def test_families(spdx, family):
    assert license_family(spdx) == family
