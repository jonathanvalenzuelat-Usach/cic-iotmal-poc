# CIC-YNU-IoTMal vs CIC-IDS2017: PoC de detección de intrusiones

[Abrir comparación de datasets en Google Colab](https://colab.research.google.com/github/jonathanvalenzuelat-Usach/cic-iotmal-poc/blob/master/notebooks/03_comparacion_datasets.ipynb)

[Abrir experimento de semana 3 en Google Colab](https://colab.research.google.com/github/jonathanvalenzuelat-Usach/cic-iotmal-poc/blob/master/notebooks/02_experimentos_hipotesis.ipynb)

[Abrir PoC preliminar en Google Colab](https://colab.research.google.com/github/jonathanvalenzuelat-Usach/cic-iotmal-poc/blob/master/notebooks/01_PoC_preliminar.ipynb)

Repositorio público: https://github.com/jonathanvalenzuelat-Usach/cic-iotmal-poc

## Presentación de Entrega 2

- [Presentación PPTX ordenada](docs/Entrega_2_PoC_CIC_YNU_IoTMal_2026_ordenada.pptx)

Proyecto de experimentación computacional que compara, como benchmarks binarios independientes, el dataset **CIC-IDS2017** con **CIC-YNU-IoTMal 2026**.

## Pregunta de investigación

¿Un modelo entrenado con variables de flujo de red del dataset CIC-YNU-IoTMal 2026 distingue entre tráfico benigno y malicioso con desempeño suficiente y estable frente a CIC-IDS2017?

## Hipótesis

**H1:** Para clasificación binaria, CIC-YNU-IoTMal permite obtener al menos 0.03 de mejora en F1 o recall respecto de la línea base propuesta con CIC-IDS2017.

**H0:** No existe mejora estadística relevante de al menos 0.03.

## Estructura

- `src/`: cargadores, modelos y pruebas estadísticas.
- `notebooks/`: PoC inicial, análisis exploratorio y comparación reproducible de ambos datasets.
- `results/`: métricas del experimento, balance de muestras e intervalos bootstrap versionados.
- `docs/`: presentación y documentación entregable.
- `tests/`: pruebas mínimas de integridad.

## Guía del código

Consulta la [guía comentada del código](docs/GUIA_DEL_CODIGO.md) para entender
los módulos, sus funciones, las celdas del notebook, las métricas y las
limitaciones actuales del PoC.

## Ejecución rápida

```bash
python -m pip install -r requirements.txt
python -m pytest tests
$env:CIC_IDS2017_DIR = "C:\Users\Hp\Documents\Modulo 3\Experimentacion Computacional\CIC-IDS-2017\CSVs\MachineLearningCSV\MachineLearningCVE"
jupyter notebook notebooks/03_comparacion_datasets.ipynb
```

`CIC_IDS2017_DIR` debe apuntar a la carpeta `MachineLearningCVE` que contiene
los CSV del dataset. CIC-IDS2017 no se copia al repositorio debido a su tamaño;
cada usuario debe obtenerlo desde la fuente del dataset. En Colab, monta el
almacenamiento que contiene esos CSV y configura la misma variable antes de
ejecutar todas las celdas.

### Resultados de la comparación de datasets

La comparación usa los ocho CSV de `MachineLearningCVE` y el Parquet x86 de
CIC-YNU-IoTMal. Se leyeron 2 273 097 flujos benignos y 557 646 maliciosos de
CIC-IDS2017, además de 82 622 benignos y 373 019 maliciosos de IoTMal. De cada
dataset se seleccionaron 10 000 filas por clase y se evaluó un holdout
estratificado 80/20. Los modelos se entrenan por separado porque los esquemas
de variables difieren (78 variables en CIC-IDS2017 y 39 en IoTMal); no es un
experimento de transferencia entre datasets.

| Dataset | Modelo | Precisión | Recall | F1 |
|---|---|---:|---:|---:|
| CIC-IDS2017 | Regresión logística | 0.9378 | 0.9420 | 0.9399 |
| CIC-IDS2017 | Árbol de decisión | 0.9940 | 0.9980 | 0.9960 |
| CIC-IDS2017 | Random Forest | 0.9960 | 0.9925 | 0.9942 |
| CIC-IDS2017 | KNN | 0.9715 | 0.9875 | 0.9794 |
| CIC-YNU-IoTMal x86 | Regresión logística | 0.9974 | 0.9660 | 0.9815 |
| CIC-YNU-IoTMal x86 | Árbol de decisión | 0.9863 | 0.9700 | 0.9781 |
| CIC-YNU-IoTMal x86 | Random Forest | 0.9985 | 0.9725 | 0.9853 |
| CIC-YNU-IoTMal x86 | KNN | 0.9918 | 0.9715 | 0.9816 |

Como H1 no fija un clasificador, se evaluaron sus dos métricas en los cuatro
modelos (ocho comparaciones) y se usaron intervalos bootstrap al 99,375%
(ajuste Bonferroni, confianza familiar 95%). Regresión logística obtuvo
**ΔF1 = +0,0416**, pero su intervalo [0,0298, 0,0538] incluye valores por
debajo del umbral +0,03. Para recall, **Δ = +0,0240** y el intervalo es
[0,0060, 0,0420]. Por ello, aunque el aumento puntual de F1 supera el umbral,
la evidencia ajustada no permite afirmar que la mejora mínima se cumpla:
**H1 queda inconclusa**. Random Forest, en cambio, obtuvo ΔF1 = -0,0089
(IC [-0,0153, -0,0028]) y Δrecall = -0,0200 (IC [-0,0315, -0,0090]).

Los intervalos cuantifican variación de las observaciones del holdout; no
incluyen la variación por volver a entrenar o cambiar de captura.

Las evidencias exportadas están en:

- [Métricas por modelo](results/comparacion_modelos_cic_ids2017_iotmal.csv)
- [Intervalos y contraste de H1](results/hipotesis_cic_ids2017_iotmal_bootstrap.csv)
- [Tamaños y balance de las muestras](results/resumen_muestras_cic_ids2017_iotmal.csv)
- [Notebook comparativo ejecutable](notebooks/03_comparacion_datasets.ipynb)
- [Guía comentada del código](docs/GUIA_DEL_CODIGO.md)

### Variabilidad al reducir la muestra

Para observar cuánto dependen las métricas del tamaño de la muestra y de la
partición aleatoria, `scripts/analisis_variabilidad.py` repite el entrenamiento
20 veces para muestras balanceadas de 1 000, 2 500, 5 000 y 10 000 filas por
clase, en ambos datasets. Cada repetición usa un muestreo y un holdout
estratificado 80/20 con semillas distintas. Se reportan precisión, recall y F1
por modelo, además de su desviación estándar y percentiles 5 y 95.

En regresión logística, la desviación estándar de F1 bajó de 0,0123 a
0,0035 en CIC-IDS2017 y de 0,0075 a 0,0015 en IoTMal al pasar de 1 000 a
10 000 filas por clase. En Random Forest bajó de 0,0051 a 0,0010 y de
0,0080 a 0,0019, respectivamente.

La siguiente tabla muestra la diferencia **IoTMal menos CIC-IDS2017** en F1 y
recall para cada tamaño de muestra. P5-P95 son los percentiles observados entre
las 20 repeticiones, no intervalos de confianza. La última columna indica en
qué porcentaje de repeticiones la diferencia alcanzó al menos +0,03.

| Filas por clase | Modelo | Métrica | Diferencia media | Desv. estándar | P5-P95 | Repeticiones con diferencia >= +0,03 |
|---:|---|---|---:|---:|---:|---:|
| 1 000 | Árbol | F1 | -0,0117 | 0,0139 | [-0,0331; +0,0033] | 0% |
| 1 000 | Árbol | Recall | -0,0155 | 0,0131 | [-0,0400; +0,0053] | 0% |
| 1 000 | KNN | F1 | +0,0139 | 0,0101 | [-0,0044; +0,0284] | 5% |
| 1 000 | KNN | Recall | -0,0138 | 0,0224 | [-0,0500; +0,0112] | 5% |
| 1 000 | Regresión logística | F1 | +0,0460 | 0,0119 | [+0,0236; +0,0605] | 90% |
| 1 000 | Regresión logística | Recall | +0,0222 | 0,0206 | [-0,0050; +0,0555] | 35% |
| 1 000 | Random Forest | F1 | -0,0103 | 0,0092 | [-0,0256; +0,0054] | 0% |
| 1 000 | Random Forest | Recall | -0,0118 | 0,0153 | [-0,0305; +0,0158] | 5% |
| 2 500 | Árbol | F1 | -0,0129 | 0,0068 | [-0,0261; -0,0049] | 0% |
| 2 500 | Árbol | Recall | -0,0155 | 0,0094 | [-0,0282; -0,0037] | 0% |
| 2 500 | KNN | F1 | +0,0050 | 0,0055 | [-0,0056; +0,0126] | 0% |
| 2 500 | KNN | Recall | -0,0159 | 0,0090 | [-0,0302; -0,0037] | 0% |
| 2 500 | Regresión logística | F1 | +0,0420 | 0,0079 | [+0,0309; +0,0510] | 95% |
| 2 500 | Regresión logística | Recall | +0,0262 | 0,0139 | [+0,0057; +0,0427] | 40% |
| 2 500 | Random Forest | F1 | -0,0097 | 0,0044 | [-0,0156; -0,0040] | 0% |
| 2 500 | Random Forest | Recall | -0,0166 | 0,0075 | [-0,0247; -0,0059] | 0% |
| 5 000 | Árbol | F1 | -0,0154 | 0,0037 | [-0,0207; -0,0100] | 0% |
| 5 000 | Árbol | Recall | -0,0211 | 0,0057 | [-0,0290; -0,0129] | 0% |
| 5 000 | KNN | F1 | -0,0018 | 0,0044 | [-0,0084; +0,0059] | 0% |
| 5 000 | KNN | Recall | -0,0200 | 0,0069 | [-0,0311; -0,0115] | 0% |
| 5 000 | Regresión logística | F1 | +0,0399 | 0,0064 | [+0,0295; +0,0498] | 90% |
| 5 000 | Regresión logística | Recall | +0,0208 | 0,0112 | [+0,0068; +0,0412] | 15% |
| 5 000 | Random Forest | F1 | -0,0118 | 0,0038 | [-0,0162; -0,0064] | 0% |
| 5 000 | Random Forest | Recall | -0,0206 | 0,0071 | [-0,0293; -0,0098] | 0% |
| 10 000 | Árbol | F1 | -0,0155 | 0,0021 | [-0,0182; -0,0118] | 0% |
| 10 000 | Árbol | Recall | -0,0220 | 0,0027 | [-0,0251; -0,0175] | 0% |
| 10 000 | KNN | F1 | -0,0033 | 0,0037 | [-0,0064; +0,0028] | 0% |
| 10 000 | KNN | Recall | -0,0194 | 0,0043 | [-0,0255; -0,0134] | 0% |
| 10 000 | Regresión logística | F1 | +0,0406 | 0,0044 | [+0,0346; +0,0470] | 100% |
| 10 000 | Regresión logística | Recall | +0,0242 | 0,0074 | [+0,0153; +0,0376] | 15% |
| 10 000 | Random Forest | F1 | -0,0102 | 0,0025 | [-0,0134; -0,0063] | 0% |
| 10 000 | Random Forest | Recall | -0,0196 | 0,0037 | [-0,0255; -0,0140] | 0% |

La ejecución requiere los CSV locales de CIC-IDS2017:

```bash
python -m scripts.analisis_variabilidad
```

Los archivos [`variabilidad_repeticiones.csv`](results/variabilidad_repeticiones.csv),
[`variabilidad_resumen.csv`](results/variabilidad_resumen.csv) y
[`variabilidad_diferencias.csv`](results/variabilidad_diferencias.csv) guardan
las mediciones individuales, el resumen de dispersión y todas las diferencias,
incluidas precisión, recall y F1, respectivamente. El experimento parte de una
muestra balanceada base de 10 000 filas por clase; por
ello, las repeticiones estiman variabilidad dentro de esa muestra base y no
sustituyen una evaluación con nuevas capturas. Con 10 000 filas se reutilizan
las mismas observaciones, por lo que la variación proviene de la partición de
entrenamiento/prueba y de la semilla del modelo; con tamaños menores, también
varían las observaciones seleccionadas. Los resúmenes son descriptivos: no
reemplazan los intervalos bootstrap ajustados usados para evaluar H1.

## Alcance del avance

Este entregable es un Proof-of-Concept, no el sistema final. La comparación
actual usa muestreo balanceado y una partición aleatoria; no evalúa generalidad
temporal, por dispositivo ni entre capturas. Las variables, dominios y
distribuciones originales de los datasets difieren, por lo que las métricas
son referencias independientes y no demuestran que un modelo entrenado en un
dataset funcione en el otro.
