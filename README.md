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

## Alcance del avance

Este entregable es un Proof-of-Concept, no el sistema final. La comparación
actual usa muestreo balanceado y una partición aleatoria; no evalúa generalidad
temporal, por dispositivo ni entre capturas. Las variables, dominios y
distribuciones originales de los datasets difieren, por lo que las métricas
son referencias independientes y no demuestran que un modelo entrenado en un
dataset funcione en el otro.
