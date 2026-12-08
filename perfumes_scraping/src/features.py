"""
Ingeniería de características: estacionalidad y ocasión de uso.

IMPORTANTE: Parfumo publica las votaciones de estación y ocasión solo a
través de un endpoint (/action/...) que su robots.txt prohíbe rastrear, así
que el scraper NO las descarga. En su lugar, aquí se ESTIMAN con un modelo
de reglas transparente, basado en conocimiento de perfumería:

  1. Cada acorde aporta puntos a cada estación / ocasión (tablas abajo),
     ponderados por el peso del acorde en la página (1 = pequeño, 3 = grande).
  2. La intensidad (promedio de duración y estela, escala 0-10), expresada
     como puntuación z respecto a la propia muestra, ajusta el resultado: los perfumes muy intensos se mueven hacia invierno/otoño,
     eventos formales y salidas nocturnas; los ligeros hacia verano, gym y
     oficina.
  3. Los puntos se normalizan para que cada perfume sume 1 (como un reparto
     de "probabilidades").

Es una aproximación, no una votación real de la comunidad. Las tablas son
fáciles de editar si quieres afinar el criterio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEASONS = ["spring", "summer", "fall", "winter"]
OCCASIONS = ["daily", "gym", "office", "formal", "night_out"]

#                     spring summer fall winter
SEASON_WEIGHTS = {
    "fresh":     (2.0, 3.0, 0.5, 0.0),
    "citrus":    (2.0, 3.0, 0.5, 0.0),
    "aquatic":   (1.5, 3.0, 0.3, 0.0),
    "green":     (3.0, 1.5, 1.0, 0.2),
    "floral":    (3.0, 1.5, 1.0, 0.5),
    "fruity":    (2.5, 2.0, 1.0, 0.5),
    "powdery":   (2.0, 0.5, 2.0, 1.5),
    "sweet":     (0.5, 0.0, 2.0, 3.0),
    "gourmand":  (0.3, 0.0, 2.5, 3.0),
    "oriental":  (0.2, 0.0, 2.5, 3.0),
    "spicy":     (0.5, 0.2, 3.0, 2.5),
    "woody":     (1.0, 0.5, 3.0, 2.0),
    "resinous":  (0.2, 0.0, 2.5, 3.0),
    "leathery":  (0.2, 0.0, 2.5, 3.0),
    "smoky":     (0.0, 0.0, 2.5, 3.0),
    "animal":    (0.2, 0.0, 2.0, 3.0),
    "earthy":    (1.0, 0.3, 3.0, 1.5),
    "creamy":    (1.0, 0.3, 2.0, 2.5),
    "synthetic": (1.5, 1.5, 1.0, 1.0),
    "chypre":    (1.5, 0.5, 3.0, 1.5),
    "aromatic":  (2.0, 1.0, 2.0, 1.0),
    "fougère":   (2.0, 1.0, 2.0, 1.0),
}

#                     daily  gym  office formal night_out
OCCASION_WEIGHTS = {
    "fresh":     (3.0, 3.0, 3.0, 1.0, 1.0),
    "citrus":    (3.0, 3.0, 2.5, 0.5, 0.5),
    "aquatic":   (3.0, 3.0, 2.0, 0.5, 0.5),
    "green":     (3.0, 2.0, 3.0, 1.0, 0.5),
    "floral":    (3.0, 0.5, 2.5, 2.0, 1.5),
    "fruity":    (3.0, 1.0, 2.0, 1.0, 2.0),
    "powdery":   (2.0, 0.0, 2.5, 2.5, 1.0),
    "sweet":     (2.0, 0.0, 0.5, 1.5, 2.5),
    "gourmand":  (1.0, 0.0, 0.3, 1.5, 3.0),
    "oriental":  (0.5, 0.0, 0.5, 3.0, 3.0),
    "spicy":     (1.5, 0.3, 1.5, 2.5, 2.0),
    "woody":     (2.5, 0.5, 2.5, 2.5, 1.5),
    "resinous":  (0.5, 0.0, 1.0, 3.0, 2.5),
    "leathery":  (0.5, 0.0, 1.0, 3.0, 2.5),
    "smoky":     (0.5, 0.0, 0.5, 2.5, 2.5),
    "animal":    (0.3, 0.0, 0.3, 2.0, 3.0),
    "earthy":    (1.5, 0.3, 1.5, 1.5, 1.0),
    "creamy":    (2.0, 0.0, 1.5, 2.0, 2.0),
    "synthetic": (2.0, 1.5, 1.5, 1.0, 1.5),
    "chypre":    (1.5, 0.0, 2.5, 3.0, 1.5),
    "aromatic":  (2.5, 1.5, 2.5, 1.5, 1.5),
    "fougère":   (2.5, 1.5, 2.5, 1.5, 1.5),
}

# Cuánto empuja la intensidad a cada categoría (exponente por unidad de z)
SEASON_INTENSITY = np.array([-0.15, -0.35, 0.15, 0.35])
OCCASION_INTENSITY = np.array([-0.05, -0.45, -0.25, 0.25, 0.30])


def _intensity(longevity: float | None, sillage: float | None) -> float:
    vals = [v for v in (longevity, sillage) if v is not None and not np.isnan(v)]
    return float(np.mean(vals)) if vals else np.nan


def _score(accords: pd.DataFrame, table: dict, labels: list[str], intensity_coef: np.ndarray, z: float) -> np.ndarray:
    total = np.zeros(len(labels))
    for accord, weight in zip(accords["accord"], accords["weight"]):
        if accord in table:
            total += weight * np.asarray(table[accord])
    if total.sum() == 0:
        total = np.ones(len(labels))
    total = total * np.exp(intensity_coef * z)
    return total / total.sum()


def estimate_season_occasion(perfumes: pd.DataFrame, accords: pd.DataFrame) -> pd.DataFrame:
    """Devuelve un DataFrame con perfume_id, una columna por estación/ocasión
    (fracción 0-1), y las etiquetas principales `main_season` y `main_occasion`."""
    by_perfume = dict(tuple(accords.groupby("perfume_id")))
    intensity = np.array([_intensity(lo, si) for lo, si in zip(perfumes["longevity_score"], perfumes["sillage_score"])])
    mu, sd = np.nanmean(intensity), np.nanstd(intensity)
    zs = np.nan_to_num((intensity - mu) / (sd if sd > 0 else 1.0), nan=0.0).clip(-2, 2)
    rows = []
    for p, z in zip(perfumes.itertuples(index=False), zs):
        acc = by_perfume.get(p.perfume_id, pd.DataFrame(columns=["accord", "weight"]))
        s = _score(acc, SEASON_WEIGHTS, SEASONS, SEASON_INTENSITY, z)
        o = _score(acc, OCCASION_WEIGHTS, OCCASIONS, OCCASION_INTENSITY, z)
        row = {"perfume_id": p.perfume_id, "intensity_z": z}
        row.update({f"season_{k}": v for k, v in zip(SEASONS, s)})
        row.update({f"occasion_{k}": v for k, v in zip(OCCASIONS, o)})
        row["main_season"] = SEASONS[int(s.argmax())]
        row["main_occasion"] = OCCASIONS[int(o.argmax())]
        rows.append(row)
    return pd.DataFrame(rows)


def fragrance_family(accords: pd.DataFrame) -> pd.Series:
    """Familia olfativa = acorde con mayor peso (el primero en la página si hay empate)."""
    return (accords.sort_values("weight", ascending=False, kind="stable")
            .drop_duplicates("perfume_id")
            .set_index("perfume_id")["accord"]
            .rename("family"))
