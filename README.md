# Detección de intrusiones: CIC-IDS2017 y CIC-YNU-IoTMal 2026

Proyecto final de Experimentación Computacional: comparar clasificadores
benigno/malicioso con validación repetida, documentar sus límites y entregar
un prototipo de inferencia reutilizable.

## Entregables

- **Notebook final:** [notebooks/03_prototipo_final.ipynb](notebooks/03_prototipo_final.ipynb)
- **Informe final:** [docs/INFORME_FINAL.md](docs/INFORME_FINAL.md)
- **Guía de reproducibilidad ACM:** [docs/REPRODUCIBILIDAD.md](docs/REPRODUCIBILIDAD.md)
- **Prototipo:** [src/prototype.py](src/prototype.py) y [scripts/train_detector.py](scripts/train_detector.py)
- **Experimento y pruebas estadísticas:** [src/final_experiment.py](src/final_experiment.py) y [src/stats_tests.py](src/stats_tests.py)
- **Presentación anterior:** [docs/Entrega_2_PoC_CIC_YNU_IoTMal_2026_ordenada.pptx](docs/Entrega_2_PoC_CIC_YNU_IoTMal_2026_ordenada.pptx)
- **Presentación final:** [docs/Entrega_4_Presentacion_Final.pptx](docs/Entrega_4_Presentacion_Final.pptx)
- **Artículo científico (PDF, versión IEEE):** [Descargar artículo](docs/Evaluaci%C3%B3n%20comparativa%20de%20clasificadores%20para%20la%20detecci%C3%B3n%20binaria%20de%20tr%C3%A1fico%20malicioso%20en%20CIC%20-%20IDS2017%20y%20CIC-YNU-IoTMal%202026.pdf)

## Pregunta e hipótesis

**Pregunta:** ¿Cómo varían precisión, recall, F1, exactitud balanceada y MCC
entre cuatro clasificadores y tres estrategias de variables, al evaluar
tráfico benigno y malicioso en CIC-IDS2017 y en las cuatro arquitecturas de
CIC-YNU-IoTMal 2026?

La hipótesis previa **H1** propone que, en una comparación binaria balanceada,
al menos un modelo obtenga en IoTMal una mejora de 0,03 en F1 o recall frente
a su evaluación independiente en CIC-IDS2017. En el holdout bootstrap anterior,
el intervalo ajustado de la regresión logística para ΔF1 fue
[0,0298; 0,0538]; como cruza el umbral +0,03, **H1 quedó inconclusa**. La
comparación no es transferencia: cada modelo se entrena y evalúa dentro de su
dataset, con esquemas de variables diferentes.

El experimento final amplía la evidencia de estabilidad entre modelos y
variables **dentro de cada fuente**, no vuelve a probar una hipótesis causal o
de transferencia entre datasets.

## Diseño experimental final

- Hasta 5.000 muestras por clase, balanceadas y seleccionadas con semilla fija.
- Validación estratificada de 5 folds, repetida 2 veces.
- Cuatro modelos: regresión logística, árbol de decisión, Random Forest y KNN.
- Tres grupos de predictores: todos, dinámicas de flujo y diez variables
  principales por información mutua. La selección de las diez variables ocurre
  dentro del fold de entrenamiento para evitar filtración de datos.
- Métricas: precisión, recall, F1, exactitud balanceada y correlación de
  Matthews (MCC).
- Comparaciones pareadas dentro de cada dataset mediante prueba t corregida de
  Nadeau-Bengio y ajuste Holm por dataset/métrica.

Los intervalos y tests de CV no hacen independientes los folds solapados ni
representan nuevas capturas. Las métricas en muestras balanceadas tampoco
estiman precisión predictiva a la prevalencia real.

La corrida completa se repitió dos veces en el mismo entorno con las mismas
entradas y parámetros; los CSV de métricas, contrastes y tamaños de muestra
resultaron idénticos byte a byte. Esto respalda la reproducibilidad local, pero
no sustituye la replicación independiente descrita en
[docs/REPRODUCIBILIDAD.md](docs/REPRODUCIBILIDAD.md).

## Ejecutar y verificar

Instala las versiones directas fijadas y verifica el proyecto:

```powershell
python -m pip install -r requirements-lock.txt
python -m pytest tests -q
```

Para repetir el experimento completo, obtén CIC-IDS2017 desde su [fuente
oficial](https://www.unb.ca/cic/datasets/ids-2017.html) y CIC-YNU-IoTMal 2026
desde [CIC/UNB](https://www.unb.ca/cic/datasets/ynu-iot-2026.html). Define las
rutas e inicia la corrida:

```powershell
$env:CIC_IDS2017_DIR = "C:\ruta\MachineLearningCVE"
python -m scripts.run_final_experiment `
  --iotmal-root "C:\ruta\CIC-YNU-IoTMal Dataset 2026" `
  --architectures arm mips mipsel x86 `
  --cic-ids-dir $env:CIC_IDS2017_DIR `
  --samples-per-class 5000 --splits 5 --repeats 2 --seed 2026
```

La carpeta `MachineLearningCVE` contiene los ocho CSV de CIC-IDS2017. En
CIC-YNU-IoTMal se esperan Parquet `pcap` por arquitectura; el Parquet ARM puede
permanecer dentro de `arm/Parquet Format.tar.xz`. No es necesario extraer SAR o
STRACE. El Parquet x86 reducido, [data/iotmal_x86.parquet](data/iotmal_x86.parquet),
permite ejecutar el flujo x86 sin obtener los otros archivos.

Las tablas de la corrida y el manifiesto se escriben en `results/`:

- `final_cv_metrics.csv`: métricas por fold, modelo y estrategia de variables.
- `final_cv_tests.csv`: contrastes corregidos y ajuste Holm.
- `final_dataset_manifest.csv`: tamaños de fuente y muestras.
- `final_run_manifest.json`: versiones, semillas, configuración y SHA-256 de
  las entradas.

El notebook final usa el mismo código y admite ejecutar x86 con los datos del
repositorio o ampliar la evaluación cuando `IOTMAL_DATA_DIR` y
`CIC_IDS2017_DIR` estén disponibles. En Google Colab abre el notebook y usa
**Run all** después de montar/obtener los datos originales. La ejecución
externa del protocolo completo todavía depende del acceso previo a esos datos;
consulta [REPRODUCIBILIDAD.md](docs/REPRODUCIBILIDAD.md).

## Prototipo de clasificación

Entrena y guarda localmente un clasificador binario:

```powershell
python -m scripts.train_detector `
  --data data/iotmal_x86.parquet `
  --architecture x86 `
  --model random_forest `
  --output models/iotmal_detector.joblib
```

`src.prototype.predict_flows` devuelve etiqueta benigna/maliciosa y
probabilidad maliciosa. El modelo es una prueba de concepto fuera de
producción; requiere validación externa, calibración y pruebas con capturas
representativas antes de usarse operativamente. Los archivos Joblib deben
cargarse solo si son de confianza.

## Estructura

```text
data/          Muestra x86 Parquet publicada
docs/          Informe, presentación y guías
notebooks/     PoC, análisis de hipótesis, comparación y prototipo final
results/       Evidencias tabulares versionadas de las corridas
scripts/       CLI de experimentación y entrenamiento
src/           Carga, modelos, estadística y prototipo
tests/         Pruebas automáticas sin depender de datasets originales
```

Los CSV originales de CIC-IDS2017 y los Parquet completos de arquitecturas no
están versionados por tamaño. El proyecto no declara aprobación ni badges ACM;
la matriz de estado y las limitaciones se explican en
[docs/REPRODUCIBILIDAD.md](docs/REPRODUCIBILIDAD.md).
