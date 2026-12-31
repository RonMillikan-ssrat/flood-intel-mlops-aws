"""The map page: every gauge has a place on it."""

from __future__ import annotations

import json
from pathlib import Path

MAP = Path(__file__).parents[1] / "map"


def test_places_are_around_houston() -> None:
    places = json.loads((MAP / "places.json").read_text())
    assert len(places) == 51
    for lid, p in places.items():
        assert p["name"], lid
        assert 29 < p["lat"] < 31, lid
        assert -97 < p["lon"] < -94, lid


def test_the_page_reads_what_is_published() -> None:
    page = (MAP / "map.html").read_text()
    assert 'read("latest.json")' in page
    assert 'read("places.json")' in page
    assert "innerHTML" not in page  # gauge names are shown as text only
