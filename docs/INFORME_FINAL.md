# Informe final: detección binaria de tráfico malicioso en CIC-IDS2017 y CIC-YNU-IoTMal

- **Autor:** Jonathan Alexis Valenzuela Tapia
- **Curso:** Experimentación Computacional, tercera parte
- **Proyecto:** comparación de clasificadores binarios y prototipo de detección
- **Fecha de entrega indicada en la pauta:** semana del 15 de diciembre de 2026

## Resumen

Se evaluó la clasificación de tráfico benigno y malicioso en CIC-IDS2017 y en
las arquitecturas ARM, MIPS, MIPSEL y x86 de CIC-YNU-IoTMal 2026. La corrida
final utilizó 5.000 flujos por clase, cuatro clasificadores, tres estrategias
de selección de variables y validación estratificada repetida de cinco folds
por dos repeticiones. Se calcularon cinco métricas y se realizaron
comparaciones pareadas con corrección de Nadeau-Bengio y ajuste Holm.

Random Forest con todas las variables obtuvo el mayor F1 promedio en cada una
de las cinco fuentes evaluadas. Los promedios variaron entre 0,9592 en ARM y
0,9946 en CIC-IDS2017. Estos valores corresponden a muestras balanceadas
aleatorias dentro de cada fuente y no miden transferencia entre datasets,
desempeño de producción ni generalización a nuevas capturas. La hipótesis
original de mejora de al menos 0,03 en IoTMal frente a CIC-IDS2017 permanece
**inconclusa**: el intervalo ajustado previo de ΔF1 de regresión logística
[0,0298; 0,0538] no garantiza que la mejora supere el umbral.

El artefacto final incorpora un notebook de ejecución, un comando de análisis,
un prototipo de predicción binaria, pruebas automáticas, dependencias fijadas y
un manifiesto con hashes de datos y código. Los datos originales pesados no
están todos publicados en el repositorio; por eso la ejecución completa desde
otra cuenta requiere obtenerlos primero.

## 1. Antecedentes y problema

Los sistemas de detección de intrusiones dependen de datasets representativos,
etiquetados y con características suficientes para evaluar clasificadores. El
artículo de Sharafaldin, Habibi Lashkari y Ghorbani analiza problemas de
datasets históricos y presenta CIC-IDS2017 como conjunto con tráfico benigno
y siete familias comunes de ataque, con más de 80 variables de tráfico
extraídas mediante CICFlowMeter.

CIC-IDS2017 y CIC-YNU-IoTMal 2026 describen capturas y dominios distintos. El
segundo dataset añade tráfico asociado a malware IoT y arquitecturas ARM,
MIPS, MIPSEL y x86, y contiene PCAP, STRACE y SAR. Este proyecto usa solamente
las tablas de flujos PCAP y agrupa `Benign` como clase 0 y cualquier otra
familia como clase 1. Para CIC-IDS2017 se utilizó la distribución preparada en
Kaggle como fuente de datos: <https://www.kaggle.com/datasets/dhoogla/cicids2017/data>.

El problema de investigación es comprobar cuán consistente resulta una
clasificación binaria de tráfico real en ambas fuentes y en las arquitecturas
disponibles, y qué configuraciones de modelos y variables ofrecen resultados
distintos. La comparación entre fuentes es descriptiva: no se entrena un
modelo en una fuente para probarlo sin reajuste en otra.

## 2. Pregunta, hipótesis y plausibilidad

**Pregunta final:** ¿Cómo varían precisión, recall, F1, exactitud balanceada y
correlación de Matthews entre cuatro clasificadores y tres estrategias de
variables, al evaluar tráfico binario en CIC-IDS2017 y en las cuatro
arquitecturas de CIC-YNU-IoTMal 2026?

**Hipótesis original H1:** con muestras balanceadas, al menos uno de los
clasificadores alcanza en CIC-YNU-IoTMal una mejora de al menos 0,03 en F1 o
recall frente a su evaluación independiente en CIC-IDS2017. H0 plantea que la
mejora mínima no queda demostrada.

La hipótesis es plausible porque ambos datasets contienen flujos etiquetados
como benignos o maliciosos y permiten evaluar los mismos algoritmos. Sin
embargo, las variables, capturas, ataques y distribuciones difieren. Entrenar
los clasificadores por separado ayuda a obtener benchmarks, pero no a aislar un
efecto causal del dataset. La prueba apropiada de transferencia necesitaría un
conjunto de variables comunes, entrenamiento en una fuente y evaluación en la
otra sin reajuste.

## 3. Diseño experimental y operacionalización

| Componente | Diseño |
|---|---|
| Fuentes | CIC-IDS2017; CIC-YNU-IoTMal ARM, MIPS, MIPSEL y x86 |
| Unidad observada | Fila de flujo de la tabla PCAP |
| Etiqueta | `Benign` = 0; otras familias = 1 |
| Tamaño analizado | 5.000 flujos benignos y 5.000 maliciosos por fuente |
| Partición | Stratified 5-fold × 2 repeticiones, semilla base 2026 |
| Modelos | Regresión logística, árbol de decisión, Random Forest y KNN |
| Variables | Todas las numéricas; dinámicas de flujo; top 10 por información mutua |
| Métricas | Precisión, recall, F1, exactitud balanceada y MCC |
| Pruebas | t corregida de Nadeau-Bengio para folds emparejados; Holm por fuente/métrica |

Las variables de identificación y etiqueta se excluyen. La imputación por
mediana se ajusta dentro del pipeline de cada fold. La selección de las diez
variables por información mutua también se ajusta dentro del fold de
entrenamiento. Los datos CIC-IDS2017 se leen por bloques para limitar memoria;
el archivo ARM de IoTMal puede permanecer dentro de su archivo tar.xz.

### Metodología de selección de clasificadores

Los “clasificadores óptimos” no se obtuvieron mediante una búsqueda automática
de hiperparámetros. Se utilizó una comparación empírica entre configuraciones
predefinidas de los cuatro algoritmos y tres estrategias de variables.

Los hiperparámetros fijos fueron: regresión logística con 1000 iteraciones
máximas; árbol de decisión con profundidad máxima 12; Random Forest con 100
árboles y profundidad máxima 12; y KNN con 5 vecinos. Regresión logística y
KNN utilizaron estandarización dentro del pipeline. Los modelos que permiten
ponderación de clases se configuraron con `class_weight="balanced"`.

Para cada fuente se construyeron las 12 configuraciones y se evaluaron sobre
los mismos diez folds de la validación estratificada repetida. En cada fold se
calculó el desempeño con las cinco métricas y se calculó el promedio de las diez
evaluaciones. Una configuración se llamó óptima dentro del conjunto estudiado
cuando obtuvo el mayor promedio de la métrica considerada. En el resumen
principal se utilizó el F1 promedio para identificar la configuración con
mayor desempeño.

Esta metodología permite seleccionar y comparar configuraciones con los
mismos datos de partición, pero no demuestra un máximo global del espacio de
hiperparámetros. No se aplicaron `GridSearchCV`, `RandomizedSearchCV`,
optimización bayesiana ni ajuste sistemático del número de vecinos, profundidad,
cantidad de árboles o umbral de clasificación. Por ello, “óptimo” debe
interpretarse como “la mejor configuración entre las alternativas evaluadas”,
no como la configuración óptima teórica ni como un diseño listo para
desplegarse en producción.

### Volumen y balance de los datos

| Fuente | Flujos benignos leídos | Flujos maliciosos leídos | Filas usadas |
|---|---:|---:|---:|
| CIC-IDS2017 | 2.273.097 | 557.646 | 5.000 por clase |
| IoTMal ARM | 51.791 | 685.860 | 5.000 por clase |
| IoTMal MIPS | 83.968 | 786.049 | 5.000 por clase |
| IoTMal MIPSEL | 81.254 | 1.022.762 | 5.000 por clase |
| IoTMal x86 | 82.622 | 373.019 | 5.000 por clase |

Las clases se balancean para facilitar la comparación de clasificadores, pero
esta elección cambia intencionalmente la proporción real de benigno/malicioso.

La prueba corregida ajusta la varianza estimada por el solapamiento entre
particiones de entrenamiento. En cada fuente y métrica se comparan de forma
bilateral las 12 configuraciones (cuatro clasificadores por tres estrategias
de variables); Holm ajusta los 66 valores p de esa familia. Los intervalos
del 95% de cada par en el CSV no son intervalos simultáneos para toda la
familia.

**Precisión** es la proporción de predicciones maliciosas que fueron correctas;
**recall**, la proporción del tráfico malicioso detectado; **F1** combina
precisión y recall mediante su media armónica; la **exactitud balanceada**
promedia recall por clase; **MCC** resume aciertos y errores de ambas clases en
un rango de −1 a +1.

## 4. Resultados finales

La tabla resume la configuración con mayor F1 promedio en cada fuente. La
selección del “mejor” modelo se realiza sobre estas mismas corridas y se
presenta como resumen descriptivo, no como una evaluación independiente de
selección de modelos.

| Fuente | Configuración con F1 promedio más alto | Precisión | Recall | F1 media ± DE | MCC |
|---|---|---:|---:|---:|---:|
| CIC-IDS2017 | Random Forest, todas | 0,9960 | 0,9933 | 0,9946 ± 0,0014 | 0,9893 |
| IoTMal ARM | Random Forest, todas | 0,9967 | 0,9244 | 0,9592 ± 0,0038 | 0,9237 |
| IoTMal MIPS | Random Forest, todas | 0,9982 | 0,9856 | 0,9918 ± 0,0018 | 0,9839 |
| IoTMal MIPSEL | Random Forest, todas | 0,9969 | 0,9872 | 0,9920 ± 0,0015 | 0,9842 |
| IoTMal x86 | Random Forest, todas | 0,9935 | 0,9746 | 0,9839 ± 0,0027 | 0,9684 |

La desviación estándar resume las diez particiones repetidas y no equivale a
un intervalo de confianza independiente. En la configuración con mayor F1,
ARM tiene recall menor que su precisión, lo que refleja más tráfico malicioso
no detectado que en las otras arquitecturas. Es una señal de que un F1 alto
por sí solo puede esconder diferencias importantes entre tipos de error.

Se realizaron **1.650 comparaciones**: 66 pares × cinco métricas × cinco
fuentes. **324** resultaron significativas después del ajuste Holm al nivel
0,05: 203 en CIC-IDS2017, 2 en ARM, 50 en MIPS, 16 en MIPSEL y 53 en x86. Las
diferencias significativas se concentran entre modelos/estrategias con
desempeño distinto; no implican que las arquitecturas difieran entre sí ni
prueban H1. El archivo completo contiene estimaciones, intervalos y valores p
sin redondeo prematuro.

### Estado de H1 entre datasets

En el análisis de holdout previo se probaron cuatro modelos y dos métricas
(ocho comparaciones) con intervalos bootstrap al 99,375%, para un 95% de
confianza familiar mediante Bonferroni:

- Regresión logística: ΔF1 = +0,0416; intervalo [0,0298; 0,0538].
- Regresión logística: Δrecall = +0,0240; intervalo [0,0060; 0,0420].
- Random Forest: ΔF1 = −0,0089; intervalo [−0,0153; −0,0028].
- Conclusión global: **H1 inconclusa**. El intervalo de F1 incluye valores
  inferiores al margen +0,03.

La corrida final no convierte estas diferencias independientes en una prueba
de transferencia; las inferencias nuevas se restringen a configuraciones
evaluadas en los mismos folds de cada fuente.

## 5. Proof-of-Concept de alta complejidad

El prototipo está compuesto por:

1. Cargadores de CSV/Parquet y normalización de etiquetas.
2. Muestreo balanceado y reproducible.
3. Pipelines de imputación, selección de variables y cuatro modelos.
4. Validación cruzada repetida y pruebas corregidas por comparaciones múltiples.
5. API de inferencia que valida las columnas, emite etiqueta y probabilidad.
6. CLI, notebook, manifiesto de ejecución y pruebas automatizadas.

El modelo guardado es demostrativo: no se propone como detector desplegable. No
se evaluaron calibración, umbral operativo, tasa de falsos positivos a
prevalencia real, captura temporal independiente ni latencia en hardware de
destino.

## 6. Reproducibilidad, validez y limitaciones

La corrida completa local se registró con CPython 3.14.7 en Windows 11,
versiones exactas en `requirements-lock.txt`, semilla 2026 y SHA-256 de los
datos. `results/final_run_manifest.json` registra además la revisión base,
estado de modificaciones y hashes del código ejecutado. Los tests no necesitan
datasets originales y se ejecutan con `python -m pytest tests -q`.

Los archivos de resultado son:

- `results/final_cv_metrics.csv`: diez folds por configuración y dataset.
- `results/final_cv_tests.csv`: comparaciones corregidas y valores p Holm.
- `results/final_dataset_manifest.csv`: filas fuente y muestras balanceadas.
- `results/final_run_manifest.json`: versiones, semillas, configuración y
  hashes reproducibles.

La matriz de disponibilidad/funcionalidad/replicación asociada a la guía ACM
está en [REPRODUCIBILIDAD.md](REPRODUCIBILIDAD.md). No se afirma evaluación
externa ni obtención de badges ACM.

Limitaciones principales:

- Los datos balanceados alteran la prevalencia y no permiten inferir el valor
  predictivo positivo en una red real.
- Los folds reutilizan flujos de la misma fuente; no hay separación temporal,
  por dispositivo, campaña o captura.
- Los datasets tienen distintas características y dominios; sus scores no son
  una prueba de superioridad causal ni de transferencia.
- Las particiones repetidas y las muestras seleccionadas no son capturas
  nuevas. La corrección de Nadeau-Bengio no reemplaza una réplica independiente.
- Los resultados dependen de la selección de arquitectura y de las reglas que
  agrupan variables de dinámica de flujo por nombre.
- Los datos CIC-IDS2017 y tres conjuntos de arquitectura IoTMal no están
  versionados en este repositorio. Un tercero debe obtenerlos antes de correr
  el análisis completo.

## 7. Referencias

1. Sharafaldin, I., Habibi Lashkari, A., & Ghorbani, A. A. (2018). “Toward
   Generating a New Intrusion Detection Dataset and Intrusion Traffic
   Characterization.” *ICISSP*, 108–116.
   https://doi.org/10.5220/0006639801080116
2. Canadian Institute for Cybersecurity. *CIC-IDS2017 Dataset*.
   https://www.unb.ca/cic/datasets/ids-2017.html
3. Dhoogla. *CIC-IDS2017 Dataset, distribución en Kaggle*.
   https://www.kaggle.com/datasets/dhoogla/cicids2017/data
4. Canadian Institute for Cybersecurity. *CIC-YNU-IoTMal Dataset 2026*.
   https://www.unb.ca/cic/datasets/ynu-iot-2026.html
5. Nadeau, C., & Bengio, Y. (2003). “Inference for the Generalization Error.”
   *Machine Learning*, 52, 239–281.
6. ACM. *Artifact Review and Badging*.
   https://www.acm.org/publications/policies/artifact-review-and-badging-current
7. Pauta del curso, *Experimentación Computacional 3ra Parte 2026*, páginas
   4–10: requerimientos de Entrega 4, estructura, notebook y ejecución Run All.
