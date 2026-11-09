"""Genera (y opcionalmente ejecuta) analisis_perfumes.ipynb a partir de celdas definidas aquí.

    python build_notebook.py            # solo genera
    python build_notebook.py --execute  # genera y ejecuta (guarda salidas y figuras)
"""

import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# ¿Qué perfumes eligen hombres y mujeres?
### Mini proyecto de web scraping + análisis de datos — Parfumo.com

**Objetivo:** extraer, analizar y visualizar los perfumes más populares para hombre y para mujer,
segmentados por **familia olfativa**, **notas** (salida, corazón y fondo), **marcas**,
**estacionalidad** y **ocasión de uso** (diario, gym, oficina, eventos formales, salida nocturna).

**Fuente:** rankings comunitarios *Popular Perfumes for Men / Women* de [Parfumo](https://www.parfumo.com),
recolectados con `src/scraper.py` (respeta `robots.txt`, espera entre peticiones y usa caché).

| Variable | Origen |
|---|---|
| Marca, año, concentración, género, rating, nº de votos | Ficha del perfume (dato real) |
| Acordes principales y su peso (1–3) | Ficha del perfume (dato real) |
| Pirámide olfativa: salida / corazón / fondo | Ficha del perfume (dato real) |
| Puntuación de duración y estela | Ficha del perfume (dato real) |
| **Estación y ocasión** | **Estimadas** con un modelo de reglas (`src/features.py`) |

> ⚠️ Parfumo solo publica las votaciones de estación/ocasión mediante un endpoint que su `robots.txt`
> prohíbe rastrear, por eso **no se descargan**: se estiman a partir de los acordes y la intensidad.
> Trata esas secciones como una aproximación razonada, no como votos de usuarios.
""")

code("""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path('src').resolve()))
from features import estimate_season_occasion, fragrance_family, SEASONS, OCCASIONS

DATA = Path('data')
FIG = Path('reports/figures')
FIG.mkdir(parents=True, exist_ok=True)

# Estilo: marcas finas, rejilla tenue, un color fijo por segmento
COLORS = {'men': '#2a78d6', 'women': '#eb6834'}
LABELS = {'men': 'Hombres', 'women': 'Mujeres'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'axes.titlecolor': INK,
    'axes.titleweight': 'bold', 'axes.titlesize': 12, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.8, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10,
})

def save(fig, name):
    fig.savefig(FIG / f'{name}.png')
""")

md("## 1. Carga y preparación de datos")

code("""
perfumes = pd.read_csv(DATA / 'perfumes.csv')
notes = pd.read_csv(DATA / 'notes.csv')
accords = pd.read_csv(DATA / 'accords.csv')

# Segmento = ranking en el que aparece el perfume (los más elegidos por hombres / por mujeres)
perfumes['segment'] = np.where(perfumes['rank_men'].notna(), 'men', 'women')
perfumes['rank'] = perfumes['rank_men'].fillna(perfumes['rank_women']).astype(int)
perfumes['year'] = perfumes['year'].astype('Int64')

perfumes = perfumes.merge(fragrance_family(accords), left_on='perfume_id', right_index=True, how='left')
perfumes = perfumes.merge(estimate_season_occasion(perfumes, accords), on='perfume_id', how='left')

seg = perfumes.set_index('perfume_id')['segment']
notes['segment'] = notes['perfume_id'].map(seg)
accords['segment'] = accords['perfume_id'].map(seg)

print(f"Perfumes: {len(perfumes)}  |  notas: {len(notes)}  |  acordes: {len(accords)}")
print(perfumes['segment'].value_counts().rename(LABELS).to_string())
perfumes[['rank', 'segment', 'brand', 'name', 'year', 'gender', 'rating', 'rating_count', 'family', 'main_season', 'main_occasion']].head(10)
""")

code("""
# Calidad de datos: nulos por columna y etiqueta de género de la ficha frente al ranking
print(perfumes[['brand', 'year', 'concentration', 'gender', 'rating', 'longevity_score', 'sillage_score', 'family']].isna().sum().to_string())
print()
print(pd.crosstab(perfumes['segment'].map(LABELS), perfumes['gender'].fillna('sin dato'), margins=True))
""")

md("""
## 2. Top 10 de cada ranking

La posición viene del ranking comunitario de Parfumo (rating ponderado de perfumes populares).
El número de votos (`rating_count`) sirve como medida de **qué tanto se eligen**.
""")

code("""
cols = ['rank', 'brand', 'name', 'year', 'rating', 'rating_count', 'family']
for s in ['men', 'women']:
    print(f"\\n=== {LABELS[s]} ===")
    print(perfumes[perfumes.segment == s].sort_values('rank')[cols].head(10).to_string(index=False))
""")

code("""
# Los más votados (más "elegidos") de cada segmento
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, s in zip(axes, ['men', 'women']):
    d = perfumes[perfumes.segment == s].nlargest(12, 'rating_count').iloc[::-1]
    ax.barh(d['brand'] + ' – ' + d['name'], d['rating_count'], color=COLORS[s], height=0.6)
    ax.set_title(f'{LABELS[s]}: perfumes con más votos')
    ax.set_xlabel('Número de votos en Parfumo')
    ax.grid(axis='y', visible=False)
fig.tight_layout(); save(fig, '01_mas_votados')
""")

md("## 3. Marcas")

code("""
brand_counts = (perfumes.groupby(['brand', 'segment']).size().unstack(fill_value=0)
                .reindex(columns=['men', 'women'], fill_value=0))
brand_counts['total'] = brand_counts.sum(axis=1)
top_brands = brand_counts.sort_values('total', ascending=False).head(15)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
order = top_brands.index[::-1]
for ax, s in zip(axes, ['men', 'women']):
    ax.barh(order, top_brands.loc[order, s], color=COLORS[s], height=0.6)
    ax.set_title(f'{LABELS[s]}')
    ax.set_xlabel('Perfumes en el top 100')
    ax.grid(axis='y', visible=False)
fig.suptitle('Marcas con más perfumes en los rankings', fontweight='bold')
fig.tight_layout(); save(fig, '02_marcas')
top_brands
""")

code("""
# Calidad promedio por marca (marcas con al menos 3 perfumes en los rankings)
(perfumes.groupby('brand')
 .agg(perfumes=('name', 'size'), rating_medio=('rating', 'mean'), votos_totales=('rating_count', 'sum'))
 .query('perfumes >= 3').sort_values('rating_medio', ascending=False).round(2))
""")

md("""
## 4. Tipo de fragancia (familia olfativa y acordes)

La **familia** de cada perfume es su acorde dominante (el de mayor peso en la ficha).
Además se compara la presencia de cada acorde, ponderada por su peso.
""")

code("""
fam = (pd.crosstab(perfumes['family'], perfumes['segment'], normalize='columns') * 100).reindex(columns=['men', 'women'])
fam = fam.loc[fam.max(axis=1).sort_values().index]

fig, ax = plt.subplots(figsize=(8, 6))
y = np.arange(len(fam))
h = 0.38
for i, s in enumerate(['men', 'women']):
    ax.barh(y + (i - 0.5) * h, fam[s], height=h - 0.04, color=COLORS[s], label=LABELS[s])
ax.set_yticks(y, fam.index.str.capitalize())
ax.set_xlabel('% de perfumes del segmento')
ax.set_title('Familia olfativa dominante')
ax.legend(frameon=False, loc='lower right')
ax.grid(axis='y', visible=False)
fig.tight_layout(); save(fig, '03_familias')
fam.round(1).iloc[::-1]
""")

code("""
# Presencia ponderada de acordes: suma de pesos / nº de perfumes del segmento
n_seg = perfumes['segment'].value_counts()
acc = (accords.groupby(['accord', 'segment'])['weight'].sum().unstack(fill_value=0)
       .reindex(columns=['men', 'women'], fill_value=0).div(n_seg))
acc['diferencia'] = acc['men'] - acc['women']
acc = acc.sort_values('diferencia')

fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(acc.index.str.capitalize(), acc['diferencia'],
        color=np.where(acc['diferencia'] > 0, COLORS['men'], COLORS['women']), height=0.6)
ax.axvline(0, color=INK2, lw=1)
ax.set_title('¿Qué acordes distinguen a cada segmento?')
ax.set_xlabel('← más en Mujeres        peso medio del acorde        más en Hombres →')
ax.grid(axis='y', visible=False)
fig.tight_layout(); save(fig, '04_acordes_diferencia')
acc.round(2).iloc[::-1]
""")

md("""
## 5. Notas: salida, corazón y fondo

Solo cuentan las notas de perfumes **con pirámide** (los que tienen lista plana se analizan aparte).
Se muestra el % de perfumes del segmento que incluye cada nota en esa capa.
""")

code("""
pyr = notes[notes.layer.isin(['top', 'heart', 'base'])]
n_pyr = pyr.drop_duplicates('perfume_id')['segment'].value_counts()
print('Perfumes con pirámide:', n_pyr.rename(LABELS).to_dict())
print('Perfumes con lista plana de notas:', notes[notes.layer == 'flat'].drop_duplicates('perfume_id')['segment'].value_counts().rename(LABELS).to_dict())

LAYER_ES = {'top': 'Salida', 'heart': 'Corazón', 'base': 'Fondo'}
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
top_notes = {}
for r, s in enumerate(['men', 'women']):
    for c, layer in enumerate(['top', 'heart', 'base']):
        d = pyr[(pyr.segment == s) & (pyr.layer == layer)].drop_duplicates(['perfume_id', 'note'])
        share = (d['note'].value_counts() / n_pyr[s] * 100).head(10)
        top_notes[(LABELS[s], LAYER_ES[layer])] = share.round(1)
        ax = axes[r, c]
        ax.barh(share.index[::-1], share.values[::-1], color=COLORS[s], height=0.6)
        ax.set_title(f'{LABELS[s]} · notas de {LAYER_ES[layer].lower()}')
        ax.set_xlabel('% de perfumes')
        ax.grid(axis='y', visible=False)
fig.tight_layout(); save(fig, '05_notas_piramide')
""")

code("""
# Tabla resumen: top 5 notas por capa y segmento
pd.DataFrame({k: [f'{n} ({v}%)' for n, v in s.head(5).items()] for k, s in top_notes.items()})
""")

code("""
# Notas más frecuentes sin importar la capa (incluye perfumes sin pirámide)
any_note = notes.drop_duplicates(['perfume_id', 'note'])
overall = (any_note.groupby(['note', 'segment']).size().unstack(fill_value=0)
           .reindex(columns=['men', 'women'], fill_value=0).div(n_seg) * 100)
overall.assign(total=overall.sum(axis=1)).sort_values('total', ascending=False).head(15).round(1)
""")

md("""
## 6. Estacionalidad (estimada)

Reparto estimado de cada perfume entre primavera, verano, otoño e invierno, según sus acordes
y su intensidad (ver `src/features.py`). Se muestra el promedio por segmento y la estación principal.
""")

SEASON_ES = "{'spring': 'Primavera', 'summer': 'Verano', 'fall': 'Otoño', 'winter': 'Invierno'}"
OCC_ES = "{'daily': 'Diario', 'gym': 'Gym / deporte', 'office': 'Oficina', 'formal': 'Evento formal', 'night_out': 'Salida nocturna'}"

code(f"""
SEASON_ES = {SEASON_ES}
OCC_ES = {OCC_ES}

def grouped_bars(table, title, name, ylabel):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(table)); w = 0.38
    for i, s in enumerate(['men', 'women']):
        bars = ax.bar(x + (i - 0.5) * w, table[s], width=w - 0.04, color=COLORS[s], label=LABELS[s])
        ax.bar_label(bars, fmt='%.0f%%', fontsize=8, color=INK2, padding=2)
    ax.set_xticks(x, table.index)
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(frameon=False); ax.grid(axis='x', visible=False)
    fig.tight_layout(); save(fig, name)

season_cols = [f'season_{{s}}' for s in SEASONS]
season_mean = (perfumes.groupby('segment')[season_cols].mean().T * 100)
season_mean.index = [SEASON_ES[c.removeprefix('season_')] for c in season_mean.index]
grouped_bars(season_mean, 'Afinidad media por estación (estimada)', '06_estaciones', '% medio de afinidad')

main_season = pd.crosstab(perfumes['main_season'].map(SEASON_ES), perfumes['segment'], normalize='columns') * 100
main_season.reindex(list(SEASON_ES.values())).round(1)
""")

md("## 7. Ocasión de uso (estimada)")

code("""
occ_cols = [f'occasion_{o}' for o in OCCASIONS]
occ_mean = perfumes.groupby('segment')[occ_cols].mean().T * 100
occ_mean.index = [OCC_ES[c.removeprefix('occasion_')] for c in occ_mean.index]
grouped_bars(occ_mean, 'Afinidad media por ocasión (estimada)', '07_ocasiones', '% medio de afinidad')

main_occ = pd.crosstab(perfumes['main_occasion'].map(OCC_ES), perfumes['segment'], normalize='columns') * 100
main_occ.reindex(list(OCC_ES.values())).fillna(0).round(1)
""")

code("""
# Mejores opciones por ocasión: los 3 perfumes con mayor afinidad (desempate por rating) en cada segmento
rows = []
for o in OCCASIONS:
    for s in ['men', 'women']:
        d = perfumes[perfumes.segment == s].sort_values([f'occasion_{o}', 'rating'], ascending=False).head(3)
        rows.append({'Ocasión': OCC_ES[o], 'Segmento': LABELS[s],
                     'Top 3': ' · '.join(d['brand'] + ' ' + d['name'])})
pd.DataFrame(rows)
""")

code("""
# Familia olfativa × ocasión principal (todos los perfumes)
ct = pd.crosstab(perfumes['family'].str.capitalize(), perfumes['main_occasion'].map(OCC_ES))
ct = ct.reindex(columns=[c for c in OCC_ES.values() if c in ct.columns])
ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(ct, annot=True, fmt='d', cmap='Blues', cbar_kws={'label': 'Nº de perfumes'},
            linewidths=2, linecolor='white', ax=ax)
ax.set_xlabel(''); ax.set_ylabel(''); ax.set_title('Familia olfativa vs. ocasión principal (estimada)')
ax.grid(False)
fig.tight_layout(); save(fig, '08_familia_ocasion')
""")

md("## 8. Rendimiento: rating, duración y estela")

code("""
metrics = ['rating', 'longevity_score', 'sillage_score', 'bottle_score']
print(perfumes.groupby('segment')[metrics].mean().rename(index=LABELS).round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for s in ['men', 'women']:
    d = perfumes[perfumes.segment == s]
    axes[0].scatter(d['rating_count'], d['rating'], s=28, color=COLORS[s], alpha=0.75,
                    edgecolor='white', linewidth=1, label=LABELS[s])
    axes[1].scatter(d['longevity_score'], d['sillage_score'], s=28, color=COLORS[s], alpha=0.75,
                    edgecolor='white', linewidth=1, label=LABELS[s])
axes[0].set_xscale('log'); axes[0].set_xlabel('Número de votos (escala log)'); axes[0].set_ylabel('Rating (0–10)')
axes[0].set_title('Popularidad vs. rating')
axes[1].set_xlabel('Duración (0–10)'); axes[1].set_ylabel('Estela (0–10)'); axes[1].set_title('Duración vs. estela')
for ax in axes: ax.legend(frameon=False)
fig.tight_layout(); save(fig, '09_rendimiento')
print('Correlación duración–estela:', round(perfumes[['longevity_score', 'sillage_score']].corr().iloc[0, 1], 2))
""")

md("""
## 9. Extra de aprendizaje automático: agrupando perfumes por estilo (K-Means)

Se representa cada perfume como un vector con el peso de cada acorde y se agrupa con K-Means
(lo visto en `clustering_kmeans.ipynb`). El número de grupos se elige con el coeficiente de silueta.

> La silueta es baja (~0.2): los estilos se solapan bastante, así que los grupos son una forma útil de
> resumir, no fronteras nítidas.
""")

code("""
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

X = accords.pivot_table(index='perfume_id', columns='accord', values='weight', fill_value=0)
X = X.div(X.sum(axis=1), axis=0)   # perfil relativo de acordes

scores = {k: silhouette_score(X, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)) for k in range(3, 11)}
best_k = max(scores, key=scores.get)
print('Silueta por k:', {k: round(v, 3) for k, v in scores.items()})
print('Mejor k:', best_k)

km = KMeans(n_clusters=best_k, n_init=10, random_state=0).fit(X)
clusters = pd.Series(km.labels_, index=X.index, name='cluster')
centroids = pd.DataFrame(km.cluster_centers_, columns=X.columns)
names = {i: ' + '.join(centroids.loc[i].nlargest(2).index.str.capitalize()) for i in centroids.index}
perfumes['estilo'] = perfumes['perfume_id'].map(clusters).map(names)

summary = (perfumes.groupby('estilo')
           .agg(perfumes=('name', 'size'),
                pct_hombres=('segment', lambda s: round((s == 'men').mean() * 100)),
                rating=('rating', 'mean'),
                ejemplo=('name', lambda s: ', '.join(perfumes.loc[s.index].nlargest(3, 'rating_count')['name'])))
           .sort_values('perfumes', ascending=False).round(2))
summary
""")

code("""
pca = PCA(n_components=2, random_state=0).fit(X)
P = pca.transform(X)
seg_x = X.index.map(seg)
fig, ax = plt.subplots(figsize=(8, 6))
for s in ['men', 'women']:
    m = np.asarray(seg_x == s)
    ax.scatter(P[m, 0], P[m, 1], s=30, color=COLORS[s], alpha=0.75, edgecolor='white', linewidth=1, label=LABELS[s])
C = pca.transform(centroids)
for i, (cx, cy) in enumerate(C):
    ax.annotate(names[i], (cx, cy), fontsize=8.5, color=INK, ha='center', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=GRID))
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.0%} varianza)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.0%} varianza)')
ax.set_title('Mapa de estilos olfativos (PCA de acordes)')
ax.legend(frameon=False)
fig.tight_layout(); save(fig, '10_mapa_estilos')
""")

md("""
## 10. Conclusiones

Las conclusiones con cifras concretas están en el `README.md` del proyecto (se escriben a partir
de las salidas de este notebook). Puntos a tener en cuenta:

- Los rankings reflejan a la **comunidad de Parfumo** (perfil entusiasta, muy europeo), no al mercado general.
- La **estacionalidad y la ocasión son estimadas**; para un análisis con votos reales haría falta
  una fuente que permita descargarlos (por ejemplo, un dataset público o una API autorizada).
- Para ampliar la muestra: `python src/scraper.py --pages 3` (300 perfumes por segmento).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = HERE / "analisis_perfumes.ipynb"

if "--execute" in sys.argv:
    from nbconvert.preprocessors import ExecutePreprocessor
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})

nbf.write(nb, out)
print("Escrito", out)
