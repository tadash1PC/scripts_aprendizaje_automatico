import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import estimate_season_occasion, fragrance_family  # noqa: E402
from parser import parse_perfume_page, parse_ranking_page  # noqa: E402

FIX = ROOT / "tests" / "fixtures"


def test_parse_ranking_page():
    rows = parse_ranking_page((FIX / "ranking.html").read_text())
    assert rows == [
        {"rank": 1, "url": "https://www.parfumo.com/Perfumes/Marca_X/perfume-a"},
        {"rank": 2, "url": "https://www.parfumo.com/Perfumes/Marca_Y/Perfume_B"},
    ]


def test_parse_perfume_page():
    d = parse_perfume_page((FIX / "perfume.html").read_text(), url="u")
    assert d["name"] == "Perfume de Prueba"
    assert d["brand"] == "Marca X"
    assert d["year"] == 2019
    assert d["concentration"] == "Eau de Parfum"
    assert d["gender"] == "women"
    assert d["rating"] == 8.1 and d["rating_count"] == 1234 and d["review_count"] == 56
    assert d["scent_type"] == "floral-fruity"
    assert (d["longevity_score"], d["sillage_score"]) == (7.4, 6.9)
    assert d["accords"] == [
        {"accord": "floral", "weight": 3},
        {"accord": "fruity", "weight": 2},
        {"accord": "sweet", "weight": 1},
    ]
    assert d["notes"] == [
        {"note": "Pear", "layer": "top"},
        {"note": "Rose", "layer": "heart"},
        {"note": "Jasmine", "layer": "heart"},
        {"note": "Vanilla", "layer": "base"},
    ]


def test_estimate_season_occasion():
    perfumes = pd.DataFrame([
        {"perfume_id": "fresco", "longevity_score": 6.0, "sillage_score": 6.0},
        {"perfume_id": "intenso", "longevity_score": 8.8, "sillage_score": 8.6},
    ])
    accords = pd.DataFrame([
        {"perfume_id": "fresco", "accord": "citrus", "weight": 3},
        {"perfume_id": "fresco", "accord": "aquatic", "weight": 2},
        {"perfume_id": "intenso", "accord": "oriental", "weight": 3},
        {"perfume_id": "intenso", "accord": "leathery", "weight": 2},
    ])
    est = estimate_season_occasion(perfumes, accords).set_index("perfume_id")
    assert est.loc["fresco", "main_season"] == "summer"
    assert est.loc["fresco", "main_occasion"] in {"gym", "daily"}
    assert est.loc["intenso", "main_season"] == "winter"
    assert est.loc["intenso", "main_occasion"] in {"formal", "night_out"}
    season_cols = [c for c in est.columns if c.startswith("season_")]
    assert est[season_cols].sum(axis=1).round(6).eq(1).all()
    assert fragrance_family(accords).to_dict() == {"fresco": "citrus", "intenso": "oriental"}
