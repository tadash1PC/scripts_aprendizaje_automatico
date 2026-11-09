# scripts_aprendizaje_automatico
Repositorio con los notebooks vistos en la clase de Aprendizaje Automático para la Gestión de datos Masivos, durante la especialidad de Ciencias de Datos en la **Universidad Autónoma de Guadalajara**, bajo la orientación del **_Dr. Paulo López Meyer_**. Este repositorio cuenta con numerosos scripts, que van desde la limpieza y preparación de datos, hasta entrenamiento, optimización y evaluación de modelos.

**SOBRE MÍ**

Soy Ingeniero en Mecatrónica (UAG) actualmente terminando la Especialidad en Ciencias de Datos. Este repositorio documenta mi proceso de aprendizaje aplicando algoritmos de machine learning a datasets reales, con énfasis en optimización de modelos y comunicación clara de resultados.

**CONTENIDO DEL REPOSITORIO**
- **_Clasificación y árboles de decisión_**
Decision_Tree.ipynb / Decision_Tree_Optimizado.ipynb — Clasificador de árbol de decisión, optimizado con GridSearchCV, validación con splits estratificados e imputación de valores nulos. Mejora de exactitud de ~65-70% (baseline) a ~74.5%.
classification.ipynb / classification_parkinsons.ipynb — Modelos de clasificación aplicados a datasets reales, incluyendo detección de Parkinson a partir de características de voz.

- **_Clustering (aprendizaje no supervisado)_**
cluster_kmeans.py / clustering_kmeans.ipynb — Segmentación con K-Means.
cluster_hierarchical.py / clustering_hierarchical.ipynb — Clustering jerárquico y dendrogramas.
cluster_dbscan.py / clustering_dbscan.ipynb — Detección de clusters basada en densidad con DBSCAN.

- **_Reglas de asociación_**
02-association-rule-mining-on-real-data.ipynb — Market Basket Analysis con el algoritmo Apriori sobre un dataset real de transacciones (BreadBasket), generación e interpretación de reglas de asociación.

- **_Series de tiempo_**
AirPassengers_Prophet.ipynb / time_series.ipynb — Modelado y pronóstico de series temporales con Prophet sobre el dataset clásico AirPassengers.

- **_Procesamiento de Lenguaje Natural (NLP)_**
sentiment_analysis.ipynb — Análisis de sentimiento sobre texto.
tf_idf.ipynb — Vectorización de texto con TF-IDF como paso previo a modelos de NLP.

- **_Deep Learning_**
Python_MNIST.py — Red neuronal convolucional (CNN) en PyTorch para reconocimiento de dígitos escritos a mano (MNIST).

- **_Otros_**
Tarea06.py, practica 1.py, practica 2.py, practica 4.py — Ejercicios y prácticas complementarias del curso.

- **_Proyecto: Web scraping de perfumes_**
perfumes_scraping/ — Scraper de Parfumo (requests + BeautifulSoup) y análisis de los 100 perfumes más populares para hombre y para mujer: marcas, familias olfativas, notas de salida/corazón/fondo, estacionalidad y ocasión de uso estimadas, y agrupación de estilos con K-Means.

**TECNOLOGÍAS UTILIZADAS**
- _Lenguaje_: Python
- _Librerías_: pandas, NumPy, scikit-learn, PyTorch, Prophet, mlxtend (Apriori), requests, BeautifulSoup
- _Herramientas_: Jupyter Notebook, VS Code, Git/GitHub

**HABILIDADES DEMOSTRADAS**
- Preparación y limpieza de datos (imputación, splits estratificados)
- Optimización de hiperparámetros (GridSearchCV)
- Algoritmos supervisados (árboles de decisión, clasificación)
- Algoritmos no supervisados (K-Means, jerárquico, DBSCAN)
- Minería de reglas de asociación (Apriori)
- Modelado de series de tiempo (Prophet)
- Fundamentos de NLP (TF-IDF, análisis de sentimiento)
- Deep learning con redes convolucionales (PyTorch)
- Web scraping responsable (robots.txt, pausas, caché) y análisis exploratorio

**CONTACTO**
- Linkedin: https://www.linkedin.com/in/jesus-antonio-prieto-064122349/
- Correo: jesusantonioprietocanez@gmail.com
