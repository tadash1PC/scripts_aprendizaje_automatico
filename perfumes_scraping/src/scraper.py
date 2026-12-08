"""
Scraper de los rankings de perfumes más populares de Parfumo.

Uso:
    python src/scraper.py --pages 1 --delay 3

Recorre /Perfumes/Tops/Men y /Perfumes/Tops/Women (100 perfumes por página),
visita la ficha de cada perfume y guarda tres CSV en data/:

    perfumes.csv  -> una fila por perfume (marca, género, rating, scores...)
    notes.csv     -> una fila por nota (perfume, nota, capa: top/heart/base/flat)
    accords.csv   -> una fila por acorde (perfume, acorde, peso 1-3)

Buenas prácticas implementadas:
  * Revisa robots.txt antes de cada URL y omite las rutas prohibidas.
  * Espera un tiempo fijo (+ aleatorio) entre peticiones.
  * Guarda el HTML en caché (data/cache/) para no repetir peticiones.
  * Reintenta con espera exponencial ante errores temporales.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import random
import sys
import time
from pathlib import Path
from urllib import robotparser

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parser import BASE_URL, parse_perfume_page, parse_ranking_page  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36 (proyecto educativo de ciencia de datos)"
)

RANKINGS = {
    "men": f"{BASE_URL}/Perfumes/Tops/Men",
    "women": f"{BASE_URL}/Perfumes/Tops/Women",
}

log = logging.getLogger("scraper")


class PoliteSession:
    """Sesión HTTP que respeta robots.txt, espera entre peticiones y usa caché."""

    def __init__(self, delay: float = 3.0, cache_dir: Path = CACHE_DIR, max_retries: int = 4):
        self.delay = delay
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en"})
        self._last_request = 0.0
        self.robots = robotparser.RobotFileParser()
        self.robots.set_url(f"{BASE_URL}/robots.txt")
        self.robots.parse(self._fetch(f"{BASE_URL}/robots.txt", use_cache=False).splitlines())

    def _cache_path(self, url: str) -> Path:
        return self.cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".html")

    def _wait(self) -> None:
        elapsed = time.monotonic() - self._last_request
        pause = self.delay + random.uniform(0, self.delay / 2)
        if elapsed < pause:
            time.sleep(pause - elapsed)
        self._last_request = time.monotonic()

    def _fetch(self, url: str, use_cache: bool = True) -> str:
        cache = self._cache_path(url)
        if use_cache and cache.exists():
            return cache.read_text(encoding="utf-8")

        for attempt in range(self.max_retries):
            self._wait()
            try:
                resp = self.session.get(url, timeout=30)
            except requests.RequestException as exc:
                log.warning("Error de red en %s: %s", url, exc)
            else:
                if resp.status_code == 200:
                    if use_cache:
                        cache.write_text(resp.text, encoding="utf-8")
                    return resp.text
                if resp.status_code == 404:
                    raise FileNotFoundError(url)
                log.warning("HTTP %s en %s", resp.status_code, url)
            time.sleep(2 ** (attempt + 1))
        raise RuntimeError(f"No se pudo descargar {url}")

    def get(self, url: str) -> str:
        if not self.robots.can_fetch(USER_AGENT, url):
            raise PermissionError(f"robots.txt no permite {url}")
        return self._fetch(url)


def collect_rankings(sess: PoliteSession, pages: int) -> pd.DataFrame:
    rows = []
    for gender, base in RANKINGS.items():
        for page in range(1, pages + 1):
            url = base if page == 1 else f"{base}?current_page={page}"
            log.info("Ranking %s, página %d", gender, page)
            for item in parse_ranking_page(sess.get(url)):
                rows.append({"ranking": gender, **item})
    return pd.DataFrame(rows)


def scrape(pages: int = 1, delay: float = 3.0, out_dir: Path = DATA_DIR) -> None:
    sess = PoliteSession(delay=delay)
    ranking = collect_rankings(sess, pages)
    log.info("%d entradas de ranking (%d perfumes únicos)", len(ranking), ranking["url"].nunique())

    perfumes, notes, accords = [], [], []
    urls = ranking["url"].drop_duplicates().tolist()
    for i, url in enumerate(urls, 1):
        try:
            d = parse_perfume_page(sess.get(url), url=url)
        except (FileNotFoundError, PermissionError, RuntimeError) as exc:
            log.warning("Omitido %s: %s", url, exc)
            continue
        pid = url.removeprefix(f"{BASE_URL}/Perfumes/")
        for n in d.pop("notes"):
            notes.append({"perfume_id": pid, **n})
        for a in d.pop("accords"):
            accords.append({"perfume_id": pid, **a})
        perfumes.append({"perfume_id": pid, **d})
        if i % 20 == 0:
            log.info("%d/%d perfumes procesados", i, len(urls))

    df = pd.DataFrame(perfumes)
    # Un perfume puede aparecer en ambos rankings; guardamos su mejor posición en cada uno
    ranks = (ranking.assign(perfume_id=ranking["url"].str.removeprefix(f"{BASE_URL}/Perfumes/"))
             .pivot_table(index="perfume_id", columns="ranking", values="rank", aggfunc="min")
             .add_prefix("rank_").reset_index())
    df = df.merge(ranks, on="perfume_id", how="left")

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "perfumes.csv", index=False)
    pd.DataFrame(notes).to_csv(out_dir / "notes.csv", index=False)
    pd.DataFrame(accords).to_csv(out_dir / "accords.csv", index=False)
    log.info("Guardados %d perfumes, %d notas, %d acordes en %s", len(df), len(notes), len(accords), out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", type=int, default=1, help="páginas de 100 perfumes por ranking (máx. 5)")
    ap.add_argument("--delay", type=float, default=3.0, help="segundos mínimos entre peticiones")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    scrape(pages=min(args.pages, 5), delay=max(args.delay, 1.0))


if __name__ == "__main__":
    main()
