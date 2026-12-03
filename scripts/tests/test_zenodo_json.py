"""`.zenodo.json` must restate `CITATION.cff` for the Zenodo GitHub integration.

A published GitHub Release makes Zenodo mint a new version of the software
record. Without `.zenodo.json` Zenodo builds that version from `CITATION.cff`,
which cannot express the `isSupplementTo` link to the preprint hub record, so
every release dropped it and needed a hand edit and re-publish. With
`.zenodo.json` present Zenodo reads it INSTEAD of `CITATION.cff`, so anything
not restated here would silently vanish from the next version. These tests
keep the two files describing the same software.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).parents[2]
ZENODO_JSON = REPO / ".zenodo.json"
CITATION = REPO / "CITATION.cff"
ORCID_URL = re.compile(r"^https://orcid\.org/(\d{4}-\d{4}-\d{4}-\d{3}[\dX])$")


@pytest.fixture(scope="module")
def zenodo() -> dict:
    return json.loads(ZENODO_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def citation() -> dict:
    return yaml.safe_load(CITATION.read_text(encoding="utf-8"))


def _words(text: str) -> str:
    return " ".join(text.split())


def test_descriptive_fields_match_citation(zenodo: dict, citation: dict) -> None:
    assert zenodo["upload_type"] == "software" == citation["type"]
    assert zenodo["title"] == citation["title"]
    assert _words(zenodo["description"]) == _words(citation["abstract"])
    assert zenodo["keywords"] == citation["keywords"]
    assert zenodo["license"] == citation["license"].lower()
    assert zenodo["notes"] == citation["message"]


def test_creators_match_citation_authors(zenodo: dict, citation: dict) -> None:
    expected = []
    for author in citation["authors"]:
        orcid = ORCID_URL.match(author["orcid"])
        assert orcid, author["orcid"]
        expected.append(
            {
                "name": f"{author['family-names']}, {author['given-names']}",
                "affiliation": author["affiliation"],
                "orcid": orcid.group(1),
            }
        )
    assert zenodo["creators"] == expected


def test_hub_link_is_the_preferred_citation(zenodo: dict, citation: dict) -> None:
    hub = citation["preferred-citation"]["doi"]
    assert {
        "identifier": hub,
        "relation": "isSupplementTo",
        "scheme": "doi",
    } in zenodo["related_identifiers"]


def test_release_specific_fields_are_left_to_the_tag(zenodo: dict) -> None:
    # A static version or date would stamp every future release with it.
    for key in ("version", "publication_date", "doi"):
        assert key not in zenodo
