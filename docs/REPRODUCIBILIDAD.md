# Reproducibilidad, replicabilidad y disponibilidad del artefacto

Este proyecto documenta sus datos, dependencias, semillas, comandos y
resultados para facilitar la inspección y repetición. La guía toma como
referencia la [política ACM de revisión de artefactos y badges](https://www.acm.org/publications/policies/artifact-review-and-badging-current).
La página de ACM no fue accesible desde este entorno al preparar la entrega;
por ello, este documento no reproduce ni sustituye sus criterios oficiales.
El proyecto **no afirma haber sido evaluado por ACM ni haber recibido un
badge**.

| Estado del artefacto | Evidencia y situación |
|---|---|
| Disponible | Parcial: el repositorio y el x86 reducido están en GitHub; los nuevos archivos de esta entrega todavía requieren publicarse para estar disponibles en el enlace externo. |
| Funcional | Verificado localmente: pruebas automáticas y corrida final en cinco fuentes completadas. |
| Reutilizable | Parcial: código, CLI, notebook, dependencias, metodología y resultados están documentados; el usuario debe obtener los datos originales no versionados. |
| Resultados reproducidos | Dos ejecuciones completas con las mismas entradas y configuración produjeron archivos CSV idénticos byte a byte; los hashes identifican las entradas y el código. |
| Replicación independiente | Pendiente: no se ha repetido desde una cuenta/ambiente externo ni con capturas independientes. |
| Badge ACM | No solicitado ni otorgado. |

## Alcance real de las afirmaciones

- **Disponibilidad:** el código, notebooks y resultados se encuentran en el
  repositorio. Los CSV originales de CIC-IDS2017 y los Parquet completos de
  ARM, MIPS y MIPSEL no están versionados. El Parquet x86 reducido sí está en
  `data/`. Que el repositorio sea accesible no implica que todos los datos de
  entrada sean descargables desde él.
- **Funcionalidad local:** los tests sintéticos prueban cargadores, validación
  estadística, la ejecución del experimento reducido y la API de predicción.
  El experimento completo de este equipo requiere los datos originales
  indicados en README.
- **Reproducción:** fija semillas, versiones de paquetes, entradas y hashes
  SHA-256 en `results/final_run_manifest.json`. La validación cruzada produce
  los mismos folds y resultados salvo pequeñas diferencias numéricas por
  bibliotecas, procesador o plataforma.
- **Comprobación local:** dos corridas consecutivas con el mismo entorno,
  código, entradas y parámetros generaron archivos idénticos byte a byte para
  `final_cv_metrics.csv`, `final_cv_tests.csv` y `final_dataset_manifest.csv`.
- **Replicación independiente:** no se afirma que otra persona haya repetido
  los experimentos en otra cuenta, ni que se hayan obtenido nuevas capturas.
  La comprobación desde un runtime externo queda pendiente hasta configurar
  datos accesibles en ese runtime.

## Repetir el experimento final localmente

1. Obtén CIC-IDS2017 desde su [fuente del Canadian Institute for
   Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html) y deja sus
   ocho CSV en la carpeta `MachineLearningCVE`.
2. Obtén CIC-YNU-IoTMal 2026 desde la [página del dataset de CIC
   (UNB)](https://www.unb.ca/cic/datasets/ynu-iot-2026.html). Para ARM se
   admite el archivo `arm/Parquet Format.tar.xz`; para los demás, apunta a la
   raíz que contiene `arm`, `mips`, `mipsel` y `x86`. También puede repetirse
   solo x86 usando `data/iotmal_x86.parquet`.
3. Usa CPython 3.14.7 y las versiones directas fijadas en
   `requirements-lock.txt`, o instala las versiones compatibles de
   `requirements.txt`. Las dependencias transitivas las resuelve pip; revisa
   las versiones efectivamente usadas en el manifiesto.
4. Desde la raíz:

   ```powershell
   python -m pip install -r requirements-lock.txt
   $env:CIC_IDS2017_DIR = "C:\ruta\CIC-IDS-2017\CSVs\MachineLearningCSV\MachineLearningCVE"
   python -m scripts.run_final_experiment `
     --iotmal-root "C:\ruta\CIC-YNU-IoTMal Dataset 2026" `
     --architectures arm mips mipsel x86 `
     --cic-ids-dir $env:CIC_IDS2017_DIR `
     --samples-per-class 5000 --splits 5 --repeats 2 --seed 2026
   python -m pytest tests -q
   ```

   El notebook `notebooks/03_prototipo_final.ipynb` ejecuta la misma
   experimentación y explica los requisitos de entrada. En Google Colab,
   configura `IOTMAL_DATA_DIR` y `CIC_IDS2017_DIR` con rutas montadas o
   descargadas antes de usar **Run All**.

5. Comprueba en `results/final_run_manifest.json` las versiones y SHA-256 de
   los archivos usados. Compara los CSV de salida con los versionados; no
   sustituyas resultados anteriores sin guardar la configuración y las
   entradas de la nueva corrida.

## Diseño y límites estadísticos

Se usan muestras balanceadas de hasta 5.000 observaciones por clase, validación
estratificada repetida (5 folds × 2 repeticiones), cuatro modelos y tres
estrategias de variables. Las diez variables principales se seleccionan dentro
del pipeline de cada fold, para evitar selección antes de separar entrenamiento
y prueba. Se reportan precisión, recall, F1, exactitud balanceada y MCC.

Las comparaciones de configuraciones dentro de cada dataset usan la prueba t
corregida de Nadeau-Bengio sobre folds pareados; los valores p se ajustan con
Holm dentro de cada dataset y métrica. Las pruebas son comparaciones de
modelos/variables dentro del mismo conjunto; **no** se aplican inferencias
pareadas entre CIC-IDS2017 e IoTMal, cuyos esquemas y observaciones son
distintos. La repetición de folds no equivale a replicar el estudio con nuevas
capturas.

La hipótesis H1 anterior (mejora mínima de 0,03 de IoTMal respecto de
CIC-IDS2017) permanece inconclusa en el holdout bootstrap previo. La
experimentación final no puede convertir la comparación de modelos entrenados
por separado en evidencia de transferencia ni atribuir causalidad a los
datasets. Para probar transferencia se requiere acordar variables comunes,
entrenar en un dataset y evaluar sin reajuste en el otro, además de fijar la
unidad independiente de muestreo/captura.

## Prototipo de inferencia

`src/prototype.py` entrena un pipeline con imputación y clasificador, conserva
las variables esperadas y emite etiqueta binaria y probabilidad de la clase
maliciosa. `scripts/train_detector.py` genera el bundle local. No es un
producto de producción: requiere validación externa, calibración, monitorización
y evaluación con prevalencia/capturas realistas. Carga únicamente archivos
Joblib de confianza.
