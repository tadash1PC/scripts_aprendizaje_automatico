"""
Parsers de HTML de Parfumo (https://www.parfumo.com).

Funciones puras: reciben HTML (str) y devuelven estructuras de Python.
No hacen peticiones de red, así que pueden probarse con fixtures locales.
"""

from __future__ import annotations

import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup

BASE_URL = "https://www.parfumo.com"

# Las páginas de perfume tienen la forma /Perfumes/<Marca>/<Perfume>
_PERFUME_URL_RE = re.compile(r"^https://www\.parfumo\.com/Perfumes/(?!Tops/|Flops/)[^/?#]+/[^/?#]+$")

# Tamaño del círculo del acorde (grande / mediano / pequeño) -> peso relativo
_ACCORD_SIZE_WEIGHT = {"s-circle_l": 3, "s-circle_m": 2, "s-circle_s": 1}

# data-nt en las notas: t = salida, m = corazón, b = fondo, n = sin pirámide
_NOTE_LAYER = {"t": "top", "m": "heart", "b": "base", "n": "flat"}

# data-type de las barras de calificación -> nombre de columna
_RATING_TYPES = {
    "scent": "scent_score",
    "durability": "longevity_score",
    "sillage": "sillage_score",
    "bottle": "bottle_score",
}


def _to_float(text: str | None) -> float | None:
    if text is None:
        return None
    text = text.strip().replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def parse_ranking_page(html: str) -> list[dict]:
    """Extrae (posición, url) de una página de ranking /Perfumes/Tops/<Men|Women>.

    Devuelve una lista ordenada de dicts {"rank": int, "url": str}.
    """
    soup = BeautifulSoup(html, "lxml")
    results: list[dict] = []
    seen: set[str] = set()

    for col in soup.select("div.pgrid div.col"):
        place = col.select_one(".place")
        link = None
        for a in col.find_all("a", href=True):
            href = urljoin(BASE_URL, a["href"])
            if _PERFUME_URL_RE.match(href):
                link = href
                break
        if link is None or link in seen:
            continue
        seen.add(link)
        rank = int(place.get_text(strip=True)) if place and place.get_text(strip=True).isdigit() else len(results) + 1
        results.append({"rank": rank, "url": link})

    return results


def _parse_gender(soup: BeautifulSoup) -> str | None:
    box = soup.select_one(".p_gender_big")
    if box is None:
        return None
    male = box.select_one(".fa-mars") is not None
    female = box.select_one(".fa-venus") is not None
    if male and female:
        return "unisex"
    if male:
        return "men"
    if female:
        return "women"
    return None


def parse_perfume_page(html: str, url: str | None = None) -> dict:
    """Extrae los datos de una página de perfume.

    Devuelve un dict con: name, brand, year, concentration, gender, rating,
    rating_count, review_count, scent_type, accords (lista de dicts
    {accord, weight}), notes (lista de dicts {note, layer}), y las
    calificaciones de aroma, duración, estela y frasco.
    """
    soup = BeautifulSoup(html, "lxml")
    data: dict = {"url": url}

    h1 = soup.select_one("h1.p_name_h1")
    brand_el = soup.select_one('h1.p_name_h1 [itemprop="brand"] [itemprop="name"]')
    if h1 is not None:
        # El nombre es el primer texto directo del h1 (antes del span de marca)
        name = next((t.strip() for t in h1.find_all(string=True, recursive=False) if t.strip()), None)
        data["name"] = name
    else:
        data["name"] = None
    data["brand"] = brand_el.get_text(strip=True) if brand_el else None

    year_el = soup.select_one('h1.p_name_h1 a[href*="/Release_Years/"]')
    data["year"] = int(year_el.get_text(strip=True)) if year_el and year_el.get_text(strip=True).isdigit() else None

    con_el = soup.select_one("h1.p_name_h1 .p_con")
    data["concentration"] = con_el.get_text(strip=True) if con_el else None

    data["gender"] = _parse_gender(soup)

    rating_el = soup.select_one('[itemprop="aggregateRating"] [itemprop="ratingValue"]')
    data["rating"] = _to_float(rating_el.get_text()) if rating_el else None
    count_el = soup.select_one('[itemprop="aggregateRating"] meta[itemprop="ratingCount"]')
    data["rating_count"] = int(count_el["content"]) if count_el and count_el.get("content", "").isdigit() else None
    rev_el = soup.select_one('[itemprop="aggregateRating"] meta[itemprop="reviewCount"]')
    data["review_count"] = int(rev_el["content"]) if rev_el and rev_el.get("content", "").isdigit() else None

    # "The scent is fresh-spicy." en la descripción
    desc_el = soup.select_one('[itemprop="description"]')
    scent_type = None
    if desc_el:
        m = re.search(r"The scent is ([\w\- ]+?)\.", desc_el.get_text(" ", strip=True))
        if m:
            scent_type = m.group(1).strip().lower()
    data["scent_type"] = scent_type

    # Barras de calificación: aroma, duración, estela, frasco
    for col in _RATING_TYPES.values():
        data[col] = None
    for item in soup.select(".rating-bars .rating-item[data-type]"):
        col = _RATING_TYPES.get(item["data-type"])
        score = item.select_one(".rating-score")
        if col and score:
            data[col] = _to_float(score.get_text())

    # Acordes principales con su peso visual
    accords = []
    header = soup.find("h2", string=lambda t: t and "Main accords" in t)
    if header is not None:
        container = header.find_next_sibling("div") or header.parent
        for c in container.select(".s-circle-container"):
            label = c.select_one(".text-xs")
            circle = c.select_one(".s-circle")
            if not label:
                continue
            weight = 1
            if circle is not None:
                for cls in circle.get("class", []):
                    weight = _ACCORD_SIZE_WEIGHT.get(cls, weight)
            accords.append({"accord": label.get_text(strip=True).lower(), "weight": weight})
    data["accords"] = accords

    # Pirámide olfativa (o lista plana si el perfume no la tiene)
    notes = []
    notes_list = soup.select_one("div.notes_list")
    if notes_list is not None:
        for n in notes_list.select("[data-n_id][data-nt]"):
            layer = _NOTE_LAYER.get(n["data-nt"], "flat")
            text = n.get_text(" ", strip=True)
            if text:
                notes.append({"note": text, "layer": layer})
    data["notes"] = notes

    return data
