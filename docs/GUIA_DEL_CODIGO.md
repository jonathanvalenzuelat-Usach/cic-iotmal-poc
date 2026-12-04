# Guía comentada del código

Esta guía recorre los módulos, funciones y notebooks del proyecto. Los avances
iniciales usan CIC-YNU-IoTMal x86; el experimento final amplía la evaluación a
ARM, MIPS, MIPSEL y x86. Los modelos se entrenan dentro de cada fuente, no es
un sistema de producción ni una prueba de transferencia entre datasets.

## Recorrido general

1. `notebooks/01_PoC_preliminar.ipynb` ejecuta la prueba inicial en
   CIC-YNU-IoTMal x86.
2. `notebooks/02_experimentos_hipotesis.ipynb` amplía esa prueba con
   validación cruzada y pruebas exploratorias.
3. `notebooks/03_comparacion_datasets.ipynb` registra el benchmark previo
   independiente entre ambos datasets.
4. `notebooks/03_prototipo_final.ipynb` ejecuta la validación repetida final y
   muestra la API de predicción binaria.
5. `src/data_loader.py` normaliza etiquetas y toma una muestra balanceada de
   CIC-IDS2017 leyendo los CSV por bloques.
6. `src/models.py` construye cuatro clasificadores reproducibles.
7. `src/final_experiment.py` prepara variables, carga arquitecturas y ejecuta
   CV repetida con tests corregidos.
8. `src/prototype.py` entrena, guarda y ejecuta el prototipo binario.
9. `src/stats_tests.py` implementa pruebas exploratorias, bootstrap y
   contrastes corregidos para CV repetida.
10. `results/` contiene las tablas de evidencia derivadas.
11. `tests/test_loader.py` verifica cargadores, balance, estadística y API del
    prototipo.
12. `src/__init__.py` identifica `src/` como el paquete importable del proyecto.

## `src/data_loader.py`

### `IOT_MALWARE_COLUMNS`

Diccionario de nombres semánticos a nombres originales de CIC-YNU-IoTMal. En
esta versión, la etiqueta categórica está en `MalwareFamily` y la arquitectura
en `Arch`. El diccionario centraliza los nombres que el cargador necesita
validar.

### `load_iotmal(path, max_rows=None)`

- Convierte la ruta recibida a `Path` y falla explícitamente si el archivo no
  existe.
- Acepta `.csv` y `.parquet`. Para CSV pandas puede limitar la lectura mediante
  `nrows`; para Parquet se aplica `head` después de cargar.
- Comprueba que existan `MalwareFamily` y `Arch`; sin ellas no se puede validar
  el esquema mínimo esperado.
- Crea `binary_label`: quita espacios y no distingue mayúsculas/minúsculas;
  `Benign` se convierte en 0 y cualquier otra familia en 1.
- Devuelve el DataFrame original con la columna binaria añadida.

El método presupone que los valores de `MalwareFamily` son texto no nulo. La
prueba existente usa un CSV pequeño para comprobar la conversión sin requerir el
dataset completo.

### `load_cic_ids2017(paths)`

Lee una lista de CSV de CIC-IDS2017. Para cada uno localiza `Label` sin
distinguir mayúsculas y espacios del encabezado, normaliza el nombre a `Label`,
y luego concatena todas las filas. Finalmente crea `binary_label` con la misma
convención: benigno 0, cualquier ataque 1.

Esta función lee archivos completos y puede requerir mucha memoria. El
experimento comparativo usa `sample_cic_ids2017` para procesar estos CSV grandes
por bloques.

### `sample_cic_ids2017(paths, samples_per_class, chunksize, random_state)`

1. Comprueba rutas, encuentra la columna `Label` aunque tenga espacios y
   valida que los archivos compartan esquema.
2. Excluye `Flow ID`, IP de origen/destino, timestamp y etiqueta; esos campos
   identifican flujos o no deben actuar como predictores.
3. Lee `chunksize` filas a la vez. Limpia y binariza `Label`, convierte
   predictores a números y convierte entradas no válidas e infinitos en
   faltantes.
4. Conserva una muestra uniforme limitada en memoria usando claves aleatorias,
   con un máximo de `samples_per_class` filas por clase.
5. Devuelve las dos clases balanceadas y guarda el recuento leído y el tamaño
   final en `DataFrame.attrs`.

## `src/models.py`

### `get_models(random_state=42)`

Devuelve un diccionario de estimadores de scikit-learn identificados por nombre:

- **`logistic`**: regresión logística, línea base lineal. Usa `StandardScaler`
  dentro de un `Pipeline` porque las magnitudes de las variables pueden variar.
- **`decision_tree`**: árbol de decisión limitado a profundidad 12. Es una
  referencia interpretable y `class_weight="balanced"` ayuda con clases
  desiguales.
- **`random_forest`**: conjunto de 100 árboles con profundidad máxima 12. La
  semilla permite repetir el resultado y `n_jobs=-1` aprovecha procesadores
  disponibles.
- **`knn`**: clasificador de cinco vecinos. También escala variables porque se
  basa en distancias.

Los pipelines hacen que el escalador se ajuste en cada fold usando únicamente
los datos de entrenamiento de ese fold, evitando que el fold de evaluación
influya en el escalado.

## `src/stats_tests.py`

### `paired_wilcoxon(scores_a, scores_b)`

Compara cada modelo presente en ambos diccionarios mediante Wilcoxon pareado.
Las listas deben tener igual longitud y posiciones correspondientes a los
mismos folds. Devuelve una tabla con las medias de ambas condiciones, la
diferencia `B - A`, el estadístico y el valor p. No se usa actualmente en el
notebook.

### `friedman_across_models(model_scores)`

Aplica la prueba de Friedman a un arreglo de resultados por modelo. Se espera
que los arreglos correspondan a las mismas particiones. Un valor p significativo
indica que hay evidencia de diferencias globales entre modelos, pero no dice
por sí solo qué pares difieren. El notebook lo aplica a los F1 de los folds.

### `corrected_repeated_cv_test(scores_a, scores_b, n_splits, ...)`

Contrasta dos configuraciones evaluadas en exactamente los mismos folds de
validación repetida. Usa la corrección de Nadeau-Bengio para aumentar la
varianza estimada por el solapamiento entre particiones de entrenamiento y
devuelve diferencia, intervalo y valor p. No se aplica entre datasets
independientes ni elimina la dependencia de observaciones reutilizadas.

### `holm_adjust(p_values)`

Aplica el ajuste secuencial de Holm a una familia de valores p. En la corrida
final la familia se define por dataset y métrica e incluye las comparaciones
pareadas entre 12 configuraciones (cuatro clasificadores por tres grupos de
variables).

### `pairwise_wilcoxon(model_scores)`

Compara cada par de clasificadores con Wilcoxon pareado sobre sus resultados
del mismo fold. Ajusta los valores p con Holm-Bonferroni para mitigar el error
por comparaciones múltiples. Es un análisis post hoc exploratorio y no prueba
la hipótesis original de comparación entre datasets.

### `bootstrap_binary_metric_differences(y_true_a, y_pred_a, y_true_b, y_pred_b, ...)`

Calcula las diferencias independientes B-A para F1 y recall. Remuestrea con
reemplazo dentro de cada clase verdadera para mantener el balance de cada
holdout y devuelve estimaciones puntuales e intervalos percentiles.

Friedman y Wilcoxon usan puntuaciones de folds que no son plenamente
independientes y por eso se interpretan como exploratorias. El bootstrap de
la comparación estima incertidumbre en las observaciones de prueba, pero no
incluye cambios por volver a entrenar o cambiar de captura.

### `src/final_experiment.py` y `notebooks/03_prototipo_final.ipynb`

El experimento final opera sobre muestras balanceadas y repite cinco folds
estratificados dos veces. Evalúa cuatro modelos (`logistic`, `decision_tree`,
`random_forest`, `knn`) y tres grupos: todas las variables numéricas,
dinámicas de flujo identificadas por nombre y diez variables elegidas por
información mutua. La selección de variables está dentro del pipeline de cada
fold, por lo que solo ve el entrenamiento.

Se calculan precisión, recall, F1, exactitud balanceada y correlación de
Matthews. Por cada dataset y métrica, se comparan las 12 configuraciones con
tests t corregidos de Nadeau-Bengio y valores p ajustados por Holm. El análisis
inferencial es **dentro de cada dataset**; métricas de esquemas diferentes no
son una prueba de transferencia. El script
`python -m scripts.run_final_experiment --help` documenta entradas y opciones.

### `src/prototype.py` y `scripts/train_detector.py`

`train_detector` compone imputación y clasificador, conserva los nombres de las
variables de entrenamiento y falla explícitamente si falta una etiqueta o una
clase. `predict_flows` exige el mismo esquema, ignora columnas adicionales y
devuelve `prediction`, `prediction_label` y probabilidad de clase maliciosa.
`save_detector` guarda el bundle mediante Joblib; solo deben cargarse archivos
de confianza. Este prototipo no es un sistema de producción.

## `tests/test_loader.py`

La función `test_iotmal_binary_label` utiliza `tmp_path`, un directorio temporal
administrado por pytest. Escribe dos filas sintéticas (una benigna y una de
Mirai), llama a `load_iotmal` y verifica que las etiquetas sean `[0, 1]`. Así,
las pruebas no necesitan conectarse a Internet ni leer los datasets grandes.
También se comprueba que CIC-IDS2017 quede balanceado al leer múltiples CSV y
que el cálculo bootstrap acepte predicciones binarias de ambos conjuntos. Las
pruebas finales verifican la t corregida y Holm, ejecutan un experimento
pequeño en datos sintéticos y validan predicción/errores del prototipo.

## `notebooks/01_PoC_preliminar.ipynb`

Las celdas están pensadas para ejecutarse en orden:

1. **Presentación:** resume el objetivo y el alcance del PoC.
2. **Instalación:** clona el repositorio en Colab, entra a su carpeta e instala
   las dependencias de `requirements.txt`.
3. **Carga:** define la URL pública del Parquet x86, crea la carpeta `data/` si
   falta, descarga el archivo cuando no está presente y usa `load_iotmal`.
   Imprime dimensiones y distribución de las clases para inspeccionar la carga.
4. **Entrenamiento y evaluación:** selecciona las columnas numéricas y excluye
   identificadores/etiquetas que no deben usarse como predictores. Toma hasta
   25 000 filas de cada clase con semilla fija, reemplaza infinitos por valores
   ausentes e imputa esos valores con la mediana dentro de cada fold. Usa cinco
   folds estratificados para mantener la proporción de clases y calcula
   precisión, recall y F1. Los resultados se resumen y guardan como CSV.
5. **Análisis estadístico:** extrae los F1 de cada clasificador y aplica la
   prueba de Friedman para evaluar si hay diferencias globales.

### `notebooks/02_experimentos_hipotesis.ipynb`

Notebook del segundo avance parcial (semana 3). Ejecuta una submuestra
estratificada de CIC-YNU-IoTMal x86, registra las métricas de los cinco folds
para precisión, recall y F1, aplica Friedman y Wilcoxon pareado con ajuste de
Holm a F1, y guarda tablas CSV en `results/`. Este análisis comprueba la
plausibilidad del PoC y explora diferencias entre modelos; no compara
CIC-YNU-IoTMal contra CIC-IDS2017 ni valida por sí solo la hipótesis original.

### `notebooks/03_comparacion_datasets.ipynb`

Esta es la comparación solicitada:

1. Lee los CSV de `MachineLearningCVE` desde `CIC_IDS2017_DIR` y el Parquet
   x86 de IoTMal desde `data/`.
2. Toma 10 000 filas por clase de cada dataset y exporta el total leído y la
   muestra usada a `results/resumen_muestras_cic_ids2017_iotmal.csv`.
3. Excluye campos no numéricos e identificadores, divide cada dataset de forma
   estratificada 80/20, imputa faltantes y entrena por separado regresión
   logística, árbol de decisión, Random Forest y KNN.
4. Calcula precisión, recall y F1 para cada modelo y guarda
   `results/comparacion_modelos_cic_ids2017_iotmal.csv`.
5. Evalúa H1 para los cuatro modelos y las dos métricas, calculando intervalos
   bootstrap para las diferencias (IoTMal menos CIC-IDS2017). Aplica un nivel
   individual 99.375% para mantener 95% de confianza familiar en las ocho
   comparaciones. La tabla `results/hipotesis_cic_ids2017_iotmal_bootstrap.csv`
   compara cada intervalo con la mejora mínima 0.03 y registra la conclusión
   global.

H1 queda inconclusa: regresión logística alcanza un ΔF1 puntual de +0.0416,
pero su intervalo ajustado [0.0298, 0.0538] incluye valores inferiores al
umbral de +0.03. El bootstrap mide incertidumbre en las observaciones del
holdout; no captura cambios por volver a entrenar o cambiar de partición/captura.

En los notebooks 01 y 02, la selección de hasta 25 000 filas por clase limita
el tiempo y la memoria en Colab; si una clase tiene menos ejemplos, se toman
todos los disponibles. La semilla fija facilita repetir el muestreo y las
particiones. Se excluyen `Hash`, `MalwareFamily`, `Arch` y `binary_label` para
evitar filtrar identificadores o etiquetas.

### Qué representan las métricas

- **Precisión:** de los flujos que el modelo marcó como maliciosos, qué
  proporción realmente era maliciosa.
- **Recall:** de los flujos maliciosos reales, qué proporción detectó el modelo.
- **F1:** media armónica de precisión y recall; equilibra falsos positivos y
  falsos negativos.

## Dependencias

`requirements.txt` declara las bibliotecas de ejecución y desarrollo:

- `pandas`, `numpy` y `pyarrow`: lectura y tratamiento tabular/Parquet.
- `scikit-learn`: pipelines, modelos, validación cruzada, imputación y métricas.
- `scipy`: pruebas estadísticas.
- `joblib`: persistencia local del prototipo.
- `pytest`: ejecución de las pruebas.
- `notebook` e `ipykernel`: ejecución local de Jupyter.
- `python-pptx`: generación de la presentación final desde los resultados.

## Ejecutar y verificar

Desde la raíz del repositorio:

```bash
python -m pip install -r requirements-lock.txt
python -m pytest tests -q
$env:CIC_IDS2017_DIR = "C:\ruta\MachineLearningCVE"
python -m scripts.run_final_experiment `
  --iotmal-root "C:\ruta\CIC-YNU-IoTMal Dataset 2026" `
  --architectures arm mips mipsel x86 `
  --cic-ids-dir $env:CIC_IDS2017_DIR `
  --samples-per-class 5000 --splits 5 --repeats 2 --seed 2026
python -m scripts.build_final_presentation
```

También se puede abrir `notebooks/03_prototipo_final.ipynb` y ejecutar todas
las celdas. Los datos originales CIC-IDS2017 y las arquitecturas completas no
se versionan; hay que obtenerlos y configurar las rutas antes de reproducir la
corrida completa. El Parquet x86 del repositorio permite ejecutar el caso x86.
El manifiesto generado documenta las entradas, la configuración, las
versiones instaladas y los hashes SHA-256.

## Límites actuales que deben tenerse presentes

- Los modelos se entrenan en cada dataset por separado: no se transfiere un
  clasificador de uno al otro y las variables no son equivalentes.
- La conversión binaria trata todas las etiquetas distintas de `Benign` como
  maliciosas; no evalúa familias de malware por separado.
- El muestreo balanceado y la división aleatoria no representan prevalencias ni
  separación temporal, por dispositivo o captura.
- El bootstrap anterior cuantifica variación de observaciones del holdout; la
  prueba corregida final compara configuraciones dentro de cada fuente, no
  datasets entre sí.
- La validación cruzada repetida reutiliza filas y no sustituye nuevas
  capturas, dispositivos o evaluación temporal.
- Los resultados no representan desempeño de producción ni generalización
  entre redes.
