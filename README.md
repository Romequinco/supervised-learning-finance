<div align="center">

# Fondo de fondos con sesgo Asia a partir de NAV de 24.800 fondos

**Limpieza de datos, regresión Fama-French por fondo, PCA y clustering para construir una cartera 70 % Asia / 30 % diversificación: Sharpe de 1,28 frente a 0,62 del ETF AAXJ, con menos retorno (CAGR del 9,86 % frente al 12,72 %), dentro de muestra**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
![Estado](https://img.shields.io/badge/estado-entregado-2B6CB0)

Máster MIAX · Machine Learning · Abril 2026<br>
Óscar Romero Quincoces

[**Notebook principal**](FONDO.ipynb) · [Cartera resultante (CSV)](data/portfolio/fondo_de_fondos.csv) · [Versión de desarrollo](dev/TAREA.ipynb)

</div>

> **EN** — Fund-of-funds with an Asia ex-Japan tilt built from 24,822 fund NAV series (2016–2021): cleaning, per-fund Fama-French 4-factor OLS, PCA and K-Means/HAC/DBSCAN clustering.
> In-sample Sharpe 1.28 vs 0.62 for the AAXJ ETF, with lower return (9.86 % vs 12.72 % CAGR) and a −20.4 % vs −33.0 % max drawdown.

---

<p align="center"><img src="docs/img/fondo_de_fondos_vs_aaxj.png" width="100%" alt="Rentabilidad acumulada del fondo de fondos frente al ETF AAXJ"></p>
<p align="center"><sub>Rentabilidad acumulada del fondo de fondos (azul) frente al ETF AAXJ (naranja) y drawdown de la cartera, enero 2016 – julio 2021.</sub></p>

## En una frase

> A partir de los NAV diarios de casi 25.000 fondos se limpia el panel, se estima para cada fondo su **exposición a
> los factores Fama-French de Asia-Pacífico**, se resume cada perfil con **PCA**, se agrupan los fondos con
> **K-Means** y se construye una cartera de 60 fondos con **70 % en el cluster Asia y 30 % en diversificadores**,
> con un máximo del 5 % por fondo.

## Resultados

Periodo de validación del 06/01/2016 al 16/07/2021 (1.392 sesiones). Es una validación **dentro de muestra**: los
pesos se fijan con datos hasta el 16/07/2021 y se evalúan sobre ese mismo periodo.

| Métrica | **Fondo de fondos** | AAXJ (referencia) |
|---|---:|---:|
| Retorno total | 68,09 % | **93,80 %** |
| CAGR | 9,86 % | **12,72 %** |
| Volatilidad anual | **7,70 %** | 20,55 % |
| Sharpe | **1,28** | 0,62 |
| Máximo drawdown | **−20,43 %** | −32,98 % |
| Information ratio | −0,152 | — |
| Tracking error | 16,99 % | — |

**Del universo a la cartera**

| Etapa | Fondos |
|---|---:|
| Fondos en `navs.pickle` | 24.822 |
| Tras exigir al menos 252 observaciones | 24.228 |
| Tras recortar bordes y excluir fondos sin NAV al cierre o con huecos | 20.919 |
| Tras excluir fondos con exceso de días extremos | 19.882 |
| Clasificados como sesgo Asia / diversificadores (OLS FF4) | 1.022 / 1.750 |
| Tras quitar 32 outliers de Mahalanobis en el espacio PCA | 2.740 |
| **Cartera final** (20 Asia + 40 diversificadores) | **60** |

<table>
<tr>
<td width="50%"><img src="docs/img/espacio_pca_asia_diversificado.png" alt="Espacio PCA con fondos Asia y diversificadores"><br><sub><b>PCA.</b> PC1 (50 % de la varianza) separa los fondos con sesgo Asia (azul) de los diversificadores (naranja).</sub></td>
<td width="50%"><img src="docs/img/clusters_kmeans_pca.png" alt="Clusters de K-Means en el espacio PCA"><br><sub><b>K-Means (k = 3).</b> Clusters «Asia puro alta volatilidad» (1.022), «Diversificador global activo» (1.687) y «Diversificador global mixto» (31).</sub></td>
</tr>
</table>

**Claves**

- La cartera gana menos que el ETF pero con un tercio de su volatilidad: Sharpe de 1,28 frente a 0,62 y caída
  máxima del −20,4 % frente al −33,0 %.
- El information ratio negativo (−0,152) indica que no bate al AAXJ en términos de riesgo activo: es una cartera
  más defensiva, no una réplica mejorada del índice.
- Cuatro componentes explican el 88,06 % de la varianza de 13 *features*; K-Means con k = 3 obtiene la mejor
  silueta (0,700) y coincide casi por completo con HAC Ward (ARI = 0,974).
- Índice de Herfindahl de 0,0286, equivalente a 35 fondos con el mismo peso.

Proyecto académico: los resultados son históricos y dentro de muestra, y no constituyen una recomendación de inversión.

## Cómo funciona

```mermaid
flowchart LR
    A["2 · Datos<br/>navs.pickle +<br/>factores Ken French"] --> B["3 · EDA<br/>cobertura, frecuencia,<br/>anomalías"]
    B --> C["4 · Limpieza<br/>exclusiones, L–V,<br/>ffill ≤ 5 días, outliers"]
    C --> D["5 · Features<br/>OLS FF4, shrinkage t,<br/>rolling 1/3/5 años"]
    D --> E["6 · PCA<br/>13 features → 4 CP,<br/>Mahalanobis"]
    E --> F["7 · Clustering<br/>K-Means, HAC, DBSCAN"]
    F --> G["8 · Cartera<br/>70/30, máx. 5 %,<br/>vs AAXJ"]
```

1. **Datos:** NAV diarios de 24.822 fondos (2016–2021) y factores diarios Fama-French Asia-Pacífico ex Japón
   (Mkt-RF, SMB, HML, RF) más momentum (WML), descargados de los ZIP de Kenneth French.
2. **EDA:** el panel `fecha × fondo` tiene un 41,25 % de NAV nulos; el 98,5 % de los fondos publica a diario y la
   mayoría de los nulos están al principio o al final de cada serie.
3. **Limpieza:** se excluyen fondos con menos de 252 observaciones, se quitan los fines de semana, se rellena hacia
   delante un máximo de 5 días, se recorta cada serie a su primer y último NAV válido y se descartan fondos con
   demasiados días extremos (P95/P98).
4. **Features:** regresión OLS de cada fondo sobre los cuatro factores, *shrinkage* de los coeficientes según su
   estadístico t (tanh, t₀ = 2) y *features* móviles a 1, 3 y 5 años (retorno activo, volatilidad, *capture ratios*,
   asimetría, curtosis, t del retorno activo). Un fondo es «Asia» si R² ≥ 0,5 y β de mercado ≥ 0,6, y
   «diversificador» si ambos están por debajo de 0,05.
5. **PCA:** foto a 16/07/2021 con 13 *features* estandarizadas; se retienen 4 componentes (≥ 85 % de varianza) y se
   eliminan 32 fondos atípicos por distancia de Mahalanobis.
6. **Clustering:** K-Means, HAC Ward y DBSCAN; gana K-Means (k = 3) por silueta y Davies-Bouldin.
7. **Cartera:** 20 mejores fondos por cluster según `0,5·z(alpha_adj) + 0,5·z(t_active_ret_1y)`, pesos
   proporcionales al score con tope del 5 % y reparto 70/30 entre clusters Asia y diversificadores.

## Reproducir

```bash
pip install numpy pandas scipy statsmodels scikit-learn matplotlib seaborn pyarrow requests yfinance jupyterlab
jupyter lab FONDO.ipynb
```

- El notebook está ejecutado y se lee en GitHub con todas sus salidas.
- `navs.pickle` (NAV de los fondos, material del máster) **no está en el repositorio** por tamaño. Para re-ejecutar
  desde cero hay que colocarlo en `DOCS_CLASE/MachineLearning/dataset/navs.pickle`, que es la ruta que espera el
  notebook (`PICKLE_PATH`).
- Los ficheros `.parquet` intermedios (`data/daily_universe/`, `data/features/`) se regeneran al ejecutar y no se
  versionan.
- Los factores se descargan de la web de Kenneth French y el AAXJ de Yahoo Finance (`yfinance`).

## Estructura

```
supervised-learning-finance/
├── FONDO.ipynb                  # notebook principal (fases 0 a 8, ejecutado)
├── dev/
│   └── TAREA.ipynb              # versión de desarrollo del notebook
├── data/
│   ├── factors/                 # factores FF Asia-Pacífico, momentum y factores unificados (CSV)
│   └── portfolio/
│       └── fondo_de_fondos.csv  # 60 fondos con cluster, peso y métricas
├── docs/img/                    # figuras del README (extraídas del notebook)
└── LICENSE
```

`DOCS_CLASE/` (material de clase del máster, con `navs.pickle`) no forma parte del repositorio.

## Créditos y licencia

Óscar Romero Quincoces. Enunciado y datos de NAV facilitados por el máster MIAX; factores de la Kenneth R. French Data
Library. Licencia MIT.

<details>
<summary>Notas de la entrega</summary>

**Contexto y enfoque.** El dataset principal es `navs.pickle`, complementado con factores Fama-French que se
descargan durante el flujo de trabajo. La lógica del proyecto separa claramente:

1. **Estructura de datos** (qué variables y objetos existen)
2. **Alineación temporal** (consistencia cronológica)
3. **Persistencia** (versionado y reutilización del dato)

Esta separación mejora la trazabilidad y evita mezclar limpieza avanzada con decisiones de alineación temporal.

**Hipótesis.** Asia tendrá mejor comportamiento relativo frente a otras regiones.

**Objetivo principal.** Construir un fondo de fondos con sesgo Asia, con una cartera robusta, interpretable y
metodológicamente consistente.

**Restricciones de inversión.** Asignación objetivo del 70 % Asia / 30 % diversificación, límite del 5 % por fondo y
aplicación de filtros mínimos de calidad.

**Flujo general del trabajo (versión original del README).**

1. Carga de NAVs desde `navs.pickle`
2. Descarga e integración de factores Fama-French
3. Estandarización de fechas y orden cronológico
4. Unificación del universo en formato diario largo
5. Controles de calidad y tratamiento de faltantes
6. Modelado supervisado (regresión y variantes)
7. Evaluación de resultados y análisis financiero

En la versión final del notebook la parte de modelado se resuelve con regresión OLS por fondo, PCA y clustering
(apartados 5 a 8). Como contraste externo del clustering se usó también GraphExt, con agrupaciones similares.

**Material de clase.** El material del máster (notebooks, diapositivas y datasets del curso) no forma parte de este
repositorio.

</details>
