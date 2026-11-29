# CIC-YNU-IoTMal vs CIC-IDS2017: PoC de detección de intrusiones

[Abrir en Google Colab](https://colab.research.google.com/github/jonathanvalenzuelat-Usach/cic-iotmal-poc/blob/master/notebooks/01_PoC_preliminar.ipynb)

Repositorio público: https://github.com/jonathanvalenzuelat-Usach/cic-iotmal-poc

## Presentación de Entrega 2

- [Presentación PPTX ordenada](docs/Entrega_2_PoC_CIC_YNU_IoTMal_2026_ordenada.pptx)

Proyecto de experimentación computacional que realiza una prueba de plausibilidad con datos reales del dataset **CIC-YNU-IoTMal 2026** y usa CIC-IDS2017 como referencia metodológica.

## Pregunta de investigación

¿Un modelo entrenado con variables de flujo de red del dataset CIC-YNU-IoTMal 2026 distingue entre tráfico benigno y malicioso con desempeño suficiente y estable frente a CIC-IDS2017?

## Hipótesis

**H1:** Para clasificación binaria, CIC-YNU-IoTMal permite obtener al menos 0.03 de mejora en F1 o Recall respecto de la línea base propuesta con CIC-IDS2017.

**H0:** No existe mejora estadística relevante de al menos 0.03.

## Estructura

- `src/`: cargadores, modelos y pruebas estadísticas.
- `notebooks/`: prueba de concepto ejecutable en Colab.
- `results/`: métricas, figuras y tablas generadas.
- `docs/`: presentación y documentación entregable.
- `tests/`: pruebas mínimas de integridad.

## Ejecución rápida

```bash
python -m pip install -r requirements.txt
python -m pytest tests
jupyter notebook notebooks/01_PoC_preliminar.ipynb
```

El notebook descarga o carga los datos disponibles y realiza muestreo estratificado, validación cruzada, comparación de modelos y análisis estadístico.

## Alcance del avance

Este entregable es un Proof-of-Concept, no el sistema final. Se limita a la arquitectura x86 del CIC-YNU-IoTMal y prueba un protocolo binario benigno/malicioso. Las otras arquitecturas se incorporarán en el diseño final.
