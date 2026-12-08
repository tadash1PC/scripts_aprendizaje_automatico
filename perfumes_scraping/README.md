# ¿Qué perfumes eligen hombres y mujeres? — Web scraping + análisis

Mini proyecto que **extrae, analiza y visualiza** los 100 perfumes más populares para hombre y los
100 más populares para mujer según la comunidad de [Parfumo](https://www.parfumo.com). Los segmenta por
**familia olfativa**, **notas** (salida, corazón y fondo), **marcas**, **estacionalidad** y **ocasión de uso**.

![Notas por capa](reports/figures/05_notas_piramide.png)

## Estructura

```
perfumes_scraping/
├── src/
│   ├── scraper.py        # descarga educada: robots.txt, pausas, reintentos y caché
│   ├── parser.py         # funciones puras HTML -> datos (probadas con fixtures)
│   └── features.py       # familia olfativa + estimación de estación/ocasión
├── data/                 # perfumes.csv, notes.csv, accords.csv (datos recolectados el 9-nov-2026)
├── analisis_perfumes.ipynb   # análisis completo con gráficas
├── build_notebook.py     # genera y ejecuta el notebook
├── reports/figures/      # gráficas exportadas en PNG
└── tests/                # pruebas del parser y de las estimaciones (pytest)
```

## Cómo usarlo

```bash
pip install -r requirements.txt
```

```bash
python src/scraper.py --pages 1 --delay 3
```

```bash
python build_notebook.py --execute
```

```bash
pytest -q tests
```

`--pages N` descarga N páginas de 100 perfumes por ranking (máximo 5). Con `--pages 1` tarda unos 13 minutos.
El HTML queda en `data/cache/`, así que volver a ejecutar el scraper no repite peticiones.

## Datos obtenidos

| Archivo | Filas | Contenido |
|---|---|---|
| `perfumes.csv` | 200 | marca, nombre, año, concentración, género, rating, nº de votos y reseñas, tipo de aroma, puntuaciones de aroma, duración, estela y frasco, posición en el ranking |
| `notes.csv` | 1,907 | nota y capa (`top` / `heart` / `base`, o `flat` si el perfume no tiene pirámide) |
| `accords.csv` | 1,000 | acordes principales con peso 1–3 (tamaño del círculo en la ficha) |

### Sobre la estacionalidad y la ocasión

Parfumo solo publica los votos de estación y ocasión a través de rutas (`/action/...`) que su
`robots.txt` **prohíbe** rastrear, así que el scraper no las descarga. En su lugar, `src/features.py`
las **estima** con un modelo de reglas transparente:

1. Cada acorde suma puntos a cada estación (primavera, verano, otoño, invierno) y ocasión
   (diario, gym/deporte, oficina, evento formal, salida nocturna), ponderados por el peso del acorde.
2. La intensidad (duración + estela, como puntuación z respecto a la muestra) desplaza el resultado:
   los perfumes más intensos tienden a invierno, eventos formales y salidas nocturnas, y los ligeros a verano, gym y oficina.
3. Se normaliza para que cada perfume reparta el 100 % entre las categorías.

Son **aproximaciones**, no votos reales. Las tablas de pesos están al inicio de `features.py` para ajustarlas.

## Hallazgos principales

**Popularidad.** El ranking masculino tiene mucha más participación: el perfume de hombre más votado
(Louis Vuitton *Imagination*, 10,141 votos) casi cuadruplica al femenino más votado (Mugler *Alien*, 2,814).
Los 5 primeros de hombre son *Imagination*, PdM *Layton*, *Dior Homme Intense*, Creed *Aventus* y Prada *L'Homme*.
En mujer son Dior *Hypnotic Poison*, *Mon Guerlain*, PdM *Delina*, Malle *Portrait of a Lady* y *Delina Exclusif*.

**Marcas.** Chanel es la marca con más presencia (20 perfumes entre ambos rankings), seguida de Guerlain (16, de los cuales 14 son de mujer),
Dior (13), YSL (11) y Parfums de Marly (11). Entre las marcas con al menos 3 perfumes, la de mejor rating medio es Roja Parfums (8.63).

**Familia olfativa.**
| Familia dominante | Hombres | Mujeres |
|---|---|---|
| Fresca | **30 %** | 4 % |
| Dulce | 22 % | **41 %** |
| Especiada | 15 % | 3 % |
| Floral | 3 % | **32 %** |

Lo que más distingue a los hombres son los acordes amaderado, especiado, cítrico y fresco. En las mujeres
destacan floral, empolvado, cremoso y gourmand.

**Notas (pirámide).**
| Capa | Hombres | Mujeres |
|---|---|---|
| Salida | bergamota (51 %), limón, lavanda, mandarina | bergamota (31 %), mandarina, pimienta rosa, neroli |
| Corazón | geranio (20 %), jazmín, canela, lavanda | jazmín (35 %), rosa (24 %), iris, azahar |
| Fondo | pachulí (37 %), vainilla, ámbar, almizcle, sándalo | vainilla (38 %), almizcle (30 %), sándalo, ámbar |

La bergamota es la nota de salida universal. La diferencia real está en el corazón (floral en mujer, aromático/especiado en hombre)
y en el fondo (pachulí frente a vainilla).

**Estación principal (estimada).** Hombres: invierno 37 %, verano 36 %, otoño 24 % y primavera 3 %.
Mujeres: invierno 53 %, primavera 26 %, otoño 11 % y verano 10 %. El ranking masculino está dividido entre perfumes frescos de
verano y especiados/dulces de invierno. El femenino es mayoritariamente de clima frío, con un bloque floral de primavera.

**Ocasión principal (estimada).**
| Ocasión | Hombres | Mujeres |
|---|---|---|
| Diario | 29 % | 37 % |
| Evento formal | 24 % | 19 % |
| Salida nocturna | 18 % | 30 % |
| Gym / deporte | 17 % | 5 % |
| Oficina | 12 % | 9 % |

**Rendimiento.** La duración y la estela están correlacionadas en 0.96 (la comunidad las vota casi igual).
El rating medio es 8.14 en hombre y 7.96 en mujer.

**Extra de ML: estilos con K-Means.** Agrupando los perfumes por su perfil de acordes (k = 7 según la silueta) aparecen estilos
como *Fresh + Citrus* (89 % de hombre), *Spicy + Woody* (83 % de hombre) y *Floral + Sweet* (97 % de mujer).
La silueta es baja (~0.23), así que los estilos se solapan y sirven para resumir, no como fronteras nítidas.

## Limitaciones

- Los rankings reflejan a la **comunidad de Parfumo** (perfil entusiasta y muy europeo), no las ventas del mercado.
- Estación y ocasión son **estimadas** (ver arriba).
- 28 perfumes no tienen pirámide (solo una lista plana de notas), así que quedan fuera del análisis por capa.
- El parser depende de la estructura HTML actual de Parfumo; si cambia, las pruebas con fixtures ayudan a ubicar qué selector falla.

## Uso responsable

El scraper solo visita rutas permitidas por `robots.txt`, espera al menos 3 segundos entre peticiones,
se identifica como proyecto educativo y guarda caché para no repetir descargas. El HTML descargado no se versiona.
Los datos se usan con fines académicos; revisa los términos de uso de Parfumo antes de cualquier otro uso.
