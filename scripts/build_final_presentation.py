"""Build the final PowerPoint from the versioned experiment result tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


TEAL = RGBColor(1, 122, 114)
DARK = RGBColor(29, 49, 61)
MUTED = RGBColor(91, 108, 116)
LIGHT = RGBColor(229, 243, 241)
PALE = RGBColor(246, 249, 249)
ORANGE = RGBColor(222, 121, 4)
WHITE = RGBColor(255, 255, 255)
FONT = "Aptos"


def _format(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _add_text(
    slide,
    text: str,
    left: float,
    top: float,
    width: float,
    height: float,
    size: int = 18,
    color: RGBColor = DARK,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
):
    shape = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.05)
    frame.margin_right = Inches(0.05)
    frame.margin_top = Inches(0.04)
    frame.margin_bottom = Inches(0.02)
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.alignment = align
    paragraph.font.name = FONT
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    return shape


def _add_bullets(slide, lines: list[str], left: float, top: float, width: float, height: float, size: int = 19):
    shape = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.12)
    frame.margin_right = Inches(0.08)
    frame.margin_top = Inches(0.06)
    for index, text in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = f"•  {text}"
        paragraph.font.name = FONT
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = DARK
        paragraph.space_after = Pt(11)
    return shape


def _add_header(slide, title: str, section: str, number: int):
    _add_text(slide, section.upper(), 0.65, 0.32, 11.9, 0.28, 10, TEAL, True)
    _add_text(slide, title, 0.65, 0.68, 12.0, 0.65, 27, DARK, True)
    rule = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0.65),
        Inches(1.43),
        Inches(12.0),
        Inches(0.035),
    )
    rule.fill.solid()
    rule.fill.fore_color.rgb = TEAL
    rule.line.fill.background()
    _add_text(
        slide,
        f"CIC-IDS2017 × CIC-YNU-IoTMal 2026  |  Entrega final  |  {number:02}",
        0.65,
        7.12,
        12.0,
        0.2,
        9,
        MUTED,
    )


def _new_slide(prs: Presentation, title: str, section: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    _add_header(slide, title, section, len(prs.slides))
    return slide


def _add_table(slide, headers: list[str], rows: list[list[str]], left: float, top: float, width: float, height: float, font_size: int = 13):
    table_shape = slide.shapes.add_table(
        len(rows) + 1,
        len(headers),
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    table = table_shape.table
    for column, header in enumerate(headers):
        cell = table.cell(0, column)
        cell.text = header
        cell.fill.solid()
        cell.fill.fore_color.rgb = TEAL
    for row_index, row in enumerate(rows, start=1):
        for column, value in enumerate(row):
            cell = table.cell(row_index, column)
            cell.text = str(value)
            cell.fill.solid()
            cell.fill.fore_color.rgb = PALE if row_index % 2 else LIGHT
    for row_index in range(len(rows) + 1):
        for column in range(len(headers)):
            cell = table.cell(row_index, column)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.name = FONT
                paragraph.font.size = Pt(font_size if row_index else font_size + 1)
                paragraph.font.bold = row_index == 0
                paragraph.font.color.rgb = WHITE if row_index == 0 else DARK
    return table_shape


def _add_card(slide, heading: str, body: str, left: float, top: float, width: float, height: float, accent: RGBColor = TEAL):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.fill.background()
    _add_text(slide, heading, left + 0.18, top + 0.15, width - 0.35, 0.4, 17, accent, True)
    _add_text(slide, body, left + 0.18, top + 0.62, width - 0.35, height - 0.75, 15, DARK)


def build() -> Path:
    results = Path("results")
    metrics = pd.read_csv(results / "final_cv_metrics.csv")
    tests = pd.read_csv(results / "final_cv_tests.csv")
    data_manifest = pd.read_csv(results / "final_dataset_manifest.csv")
    hypothesis = pd.read_csv(
        results / "hipotesis_cic_ids2017_iotmal_bootstrap.csv"
    )
    expected_sources = {
        "CIC-IDS2017",
        "CIC-YNU-IoTMal-arm",
        "CIC-YNU-IoTMal-mips",
        "CIC-YNU-IoTMal-mipsel",
        "CIC-YNU-IoTMal-x86",
    }
    missing_sources = expected_sources.difference(metrics["dataset"].unique())
    if missing_sources:
        raise ValueError(
            "La presentación final requiere la corrida de cinco fuentes; "
            f"faltan: {sorted(missing_sources)}. "
            "Ejecute scripts.run_final_experiment con las cuatro arquitecturas "
            "y CIC-IDS2017."
        )

    best = (
        metrics.groupby(["dataset", "feature_set", "model"], as_index=False)
        .agg(
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1=("f1", "mean"),
            f1_sd=("f1", "std"),
            mcc=("matthews_correlation", "mean"),
        )
        .sort_values(["dataset", "f1"], ascending=[True, False])
        .groupby("dataset", as_index=False)
        .first()
    )

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    cover = prs.slides.add_slide(prs.slide_layouts[6])
    cover.background.fill.solid()
    cover.background.fill.fore_color.rgb = DARK
    bar = cover.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0.8),
        Inches(1.15),
        Inches(0.12),
        Inches(4.5),
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = ORANGE
    bar.line.fill.background()
    _add_text(
        cover,
        "DETECCIÓN DE INTRUSIONES",
        1.25,
        1.35,
        10.8,
        0.55,
        17,
        RGBColor(113, 207, 194),
        True,
    )
    _add_text(
        cover,
        "CIC-IDS2017 y\nCIC-YNU-IoTMal 2026",
        1.25,
        2.0,
        10.9,
        1.65,
        34,
        WHITE,
        True,
    )
    _add_text(
        cover,
        "Experimentación Computacional · Presentación final",
        1.28,
        4.0,
        10.5,
        0.45,
        19,
        WHITE,
    )
    _add_text(
        cover,
        "Jonathan Alexis Valenzuela Tapia  |  Diciembre 2026",
        1.28,
        5.95,
        10.5,
        0.35,
        14,
        RGBColor(193, 209, 213),
    )

    slide = _new_slide(prs, "Problema, pregunta y alcance", "01 · Antecedentes")
    _add_card(
        slide,
        "Problema",
        "Los datasets de intrusión difieren en dominio, época, ataques y variables. Un score alto dentro de una captura no garantiza generalización.",
        0.75,
        1.85,
        5.7,
        2.0,
    )
    _add_card(
        slide,
        "Pregunta final",
        "¿Cómo varían cinco métricas entre cuatro modelos y tres estrategias de variables, en CIC-IDS2017 y las cuatro arquitecturas IoTMal?",
        6.85,
        1.85,
        5.7,
        2.0,
        ORANGE,
    )
    _add_text(
        slide,
        "Diseño comparativo de benchmarks: se entrena y evalúa por separado en cada fuente. No es transferencia ni una prueba causal de superioridad entre datasets.",
        1.0,
        4.45,
        11.2,
        1.0,
        21,
        DARK,
        True,
        PP_ALIGN.CENTER,
    )

    slide = _new_slide(prs, "Datos reales y balance de la muestra", "02 · Fuentes")
    rows = [
        [
            row.dataset,
            f"{int(row.source_rows_benign):,}".replace(",", "."),
            f"{int(row.source_rows_malicious):,}".replace(",", "."),
            f"{int(row.sample_rows_per_class):,}".replace(",", "."),
        ]
        for row in data_manifest.itertuples(index=False)
    ]
    _add_table(
        slide,
        ["Fuente", "Benignos leídos", "Maliciosos leídos", "Muestra/clase"],
        rows,
        0.8,
        1.8,
        11.7,
        3.8,
        13,
    )
    _add_text(
        slide,
        "Se usan flujos PCAP; las etiquetas se reducen a benigno (0) y malicioso (1). CIC-IDS2017 se procesa por bloques; ARM puede leerse desde su archivo Parquet comprimido.",
        0.9,
        5.9,
        11.5,
        0.7,
        15,
        MUTED,
    )

    slide = _new_slide(prs, "Diseño experimental y operacionalización", "03 · Experimentación")
    cards = [
        ("Muestra", "5.000 por clase\nSemilla 2026"),
        ("Validación", "Stratified 5-fold\n2 repeticiones"),
        ("Modelos", "Logística · Árbol\nRandom Forest · KNN"),
        ("Variables", "Todas · Dinámicas\nTop 10 por MI"),
    ]
    for index, (heading, body) in enumerate(cards):
        _add_card(
            slide,
            heading,
            body,
            0.75 + index * 3.08,
            2.1,
            2.78,
            2.0,
            ORANGE if index == 3 else TEAL,
        )
    _add_bullets(
        slide,
        [
            "Imputación y selección de variables se ajustan solo en el fold de entrenamiento.",
            "Métricas: precisión, recall, F1, exactitud balanceada y MCC.",
            "Comparaciones dentro de cada fuente: t corregida de Nadeau-Bengio y ajuste Holm.",
        ],
        1.0,
        4.55,
        11.1,
        1.7,
        17,
    )

    slide = _new_slide(prs, "Resultados por fuente", "04 · Resultados")
    best_rows = []
    for row in best.itertuples(index=False):
        best_rows.append(
            [
                row.dataset,
                f"{row.model} · {row.feature_set}",
                _format(row.precision),
                _format(row.recall),
                f"{_format(row.f1)} ± {_format(row.f1_sd)}",
                _format(row.mcc),
            ]
        )
    _add_table(
        slide,
        ["Fuente", "Mejor configuración*", "Precisión", "Recall", "F1 media ± DE", "MCC"],
        best_rows,
        0.55,
        1.8,
        12.2,
        3.9,
        10,
    )
    _add_text(
        slide,
        "* Selección descriptiva posterior entre las 12 configuraciones evaluadas; no es una evaluación independiente del proceso de selección.",
        0.8,
        5.95,
        11.6,
        0.55,
        13,
        MUTED,
    )

    slide = _new_slide(prs, "Lectura de las cuatro arquitecturas IoTMal", "05 · Resultados")
    arch_rows = []
    for row in best[best["dataset"].str.startswith("CIC-YNU-IoTMal-")].itertuples(index=False):
        arch_rows.append(
            [
                row.dataset.replace("CIC-YNU-IoTMal-", ""),
                f"{_format(row.precision)}",
                f"{_format(row.recall)}",
                f"{_format(row.f1)} ± {_format(row.f1_sd)}",
                _format(row.mcc),
            ]
        )
    _add_table(
        slide,
        ["Arquitectura", "Precisión", "Recall", "F1 media ± DE", "MCC"],
        arch_rows,
        0.8,
        1.85,
        11.7,
        3.2,
        14,
    )
    arm_row = best.loc[best["dataset"] == "CIC-YNU-IoTMal-arm"].iloc[0]
    _add_text(
        slide,
        f"Señal relevante: ARM logra precisión {_format(arm_row.precision)}, pero recall {_format(arm_row.recall)}; un F1 relativamente alto no elimina los falsos negativos.",
        1.0,
        5.45,
        11.3,
        0.85,
        18,
        DARK,
        True,
        PP_ALIGN.CENTER,
    )

    slide = _new_slide(prs, "Contrastes estadísticos", "06 · Resultados")
    counts = (
        tests.groupby("dataset")["significant_holm_0_05"]
        .sum()
        .astype(int)
        .to_dict()
    )
    sig_rows = [
        [dataset, f"{count} / 330"]
        for dataset, count in counts.items()
    ]
    _add_table(slide, ["Fuente", "Contrastes significativos*"], sig_rows, 0.85, 1.9, 5.6, 3.55, 14)
    total_sig = int(tests["significant_holm_0_05"].sum())
    _add_card(
        slide,
        "Alcance del test",
        f"{len(tests):,} contrastes totales\n{total_sig:,} significativos tras Holm\n66 pares × 5 métricas por fuente",
        7.0,
        2.2,
        5.0,
        2.5,
        ORANGE,
    )
    _add_text(
        slide,
        "* La familia de ajuste se define por dataset y métrica. Estos contrastes no comparan estadísticamente arquitecturas ni datasets.",
        0.9,
        5.85,
        11.7,
        0.6,
        14,
        MUTED,
    )

    slide = _new_slide(prs, "Hipótesis H1: resultado inconcluso", "07 · Hipótesis")
    logistic_f1 = hypothesis.loc[
        (hypothesis["model"] == "logistic") & (hypothesis["metric"] == "f1")
    ].iloc[0]
    logistic_recall = hypothesis.loc[
        (hypothesis["model"] == "logistic") & (hypothesis["metric"] == "recall")
    ].iloc[0]
    _add_card(
        slide,
        "H1",
        "IoTMal mejora F1 o recall al menos +0,03 respecto de su benchmark independiente CIC-IDS2017.",
        0.85,
        1.85,
        5.5,
        2.0,
    )
    _add_card(
        slide,
        "Regresión logística · F1",
        f"Δ = +{_format(logistic_f1.difference_b_minus_a)}\nIC ajustado [{_format(logistic_f1.ci_lower)}; {_format(logistic_f1.ci_upper)}]\nEl límite inferior queda bajo +0,03.",
        6.9,
        1.85,
        5.5,
        2.0,
        ORANGE,
    )
    _add_text(
        slide,
        f"Recall: Δ = +{_format(logistic_recall.difference_b_minus_a)}, IC [{_format(logistic_recall.ci_lower)}; {_format(logistic_recall.ci_upper)}]. Conclusión global: INCONCLUSA. La corrida final evalúa configuraciones dentro de cada dataset y no sustituye este contraste entre fuentes.",
        1.0,
        4.5,
        11.2,
        1.1,
        18,
        DARK,
        True,
        PP_ALIGN.CENTER,
    )

    slide = _new_slide(prs, "PoC final: entrenamiento e inferencia", "08 · Prototipo")
    _add_bullets(
        slide,
        [
            "Cargador etiqueta tráfico y verifica esquema.",
            "Pipeline imputa faltantes y entrena el clasificador.",
            "Predicción valida columnas y entrega clase + probabilidad maliciosa.",
            "Artefacto Joblib local; solo cargar archivos de confianza.",
        ],
        0.9,
        1.85,
        6.0,
        3.3,
        17,
    )
    _add_card(
        slide,
        "Entrenar el prototipo x86",
        "python -m scripts.train_detector\n--data data/iotmal_x86.parquet\n--architecture x86\n--model random_forest",
        7.1,
        2.1,
        5.0,
        2.6,
        ORANGE,
    )
    _add_text(
        slide,
        "Es una prueba de concepto académica: no está calibrada ni validada para operación en producción.",
        1.0,
        5.65,
        11.2,
        0.55,
        17,
        MUTED,
        True,
        PP_ALIGN.CENTER,
    )

    slide = _new_slide(prs, "Trazabilidad del código y evidencias", "09 · Implementación")
    code_rows = [
        ["src/", "Carga, modelos, estadística y API del prototipo", "Módulos Python reutilizables"],
        ["scripts/", "Corrida final, entrenamiento y construcción de PPTX", "CLI repetible"],
        ["notebooks/", "Avances y notebook final Run All", "Protocolo explicado y ejecutable"],
        ["results/", "Métricas por fold, contrastes, muestras y hashes", "CSV/JSON de la corrida"],
        ["docs/", "Informe, reproducibilidad y guía de código", "Entregables y explicación"],
        ["tests/", "Carga, estadística, muestreo y API", "11 pruebas automáticas"],
        ["data/", "Parquet x86 reducido; fuentes restantes externas", "Hash registrado en manifiesto"],
    ]
    _add_table(
        slide,
        ["Carpeta", "Responsabilidad", "Evidencia"],
        code_rows,
        0.7,
        1.75,
        11.95,
        4.7,
        12,
    )

    slide = _new_slide(prs, "Reproducibilidad y estado ACM", "10 · Artefacto")
    _add_bullets(
        slide,
        [
            "Semillas, versiones, hashes de datos/código y parámetros quedan en el manifiesto.",
            "Dos corridas completas locales produjeron CSV idénticos byte a byte.",
            "Pruebas automatizadas no requieren los datasets originales.",
            "CIC-IDS2017 y Parquet completos ARM/MIPS/MIPSEL deben obtenerse aparte.",
            "La ejecución externa completa depende de montar/descargar esas fuentes.",
            "No se afirma revisión independiente ni badge ACM; la guía documenta este estado.",
        ],
        0.9,
        1.85,
        11.5,
        3.9,
        17,
    )
    _add_text(
        slide,
        "Limitaciones: muestras balanceadas, folds solapados, sin separación temporal/captura y sin prueba de transferencia.",
        0.9,
        5.9,
        11.5,
        0.55,
        16,
        ORANGE,
        True,
        PP_ALIGN.CENTER,
    )

    slide = _new_slide(prs, "Conclusiones", "11 · Cierre")
    _add_bullets(
        slide,
        [
            "Random Forest con todas las variables tuvo el mayor F1 promedio en las cinco fuentes.",
            "El recall de ARM (0,9244) es menor que su precisión (0,9967): se requiere inspeccionar falsos negativos.",
            "Las diferencias estadísticas se interpretan solo dentro de cada fuente y tras el ajuste Holm.",
            "H1 de mejora entre datasets queda inconclusa; no se demuestra transferencia.",
            "Próximo paso: evaluar capturas/dispositivos independientes y acordar predictores comunes para una prueba de transferencia.",
        ],
        0.9,
        1.9,
        11.5,
        4.25,
        18,
    )

    slide = _new_slide(prs, "Referencias y enlaces del proyecto", "12 · Referencias")
    refs = [
        "Sharafaldin et al. (2018), Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization. DOI: 10.5220/0006639801080116.",
        "Canadian Institute for Cybersecurity: CIC-IDS2017 y CIC-YNU-IoTMal Dataset 2026.",
        "Nadeau & Bengio (2003), Inference for the Generalization Error, Machine Learning 52, 239–281.",
        "ACM Artifact Review and Badging Policy; pauta del curso Experimentación Computacional 3ra Parte 2026.",
    ]
    _add_bullets(slide, refs, 0.85, 1.8, 11.7, 2.7, 15)
    links = [
        ("Repositorio GitHub", "https://github.com/jonathanvalenzuelat-Usach/cic-iotmal-poc"),
        ("Notebook Colab", "https://colab.research.google.com/github/jonathanvalenzuelat-Usach/cic-iotmal-poc/blob/master/notebooks/03_prototipo_final.ipynb"),
        ("Informe final", "https://github.com/jonathanvalenzuelat-Usach/cic-iotmal-poc/blob/master/docs/INFORME_FINAL.md"),
        ("Política ACM", "https://www.acm.org/publications/policies/artifact-review-and-badging-current"),
    ]
    for index, (label, url) in enumerate(links):
        shape = _add_text(
            slide,
            f"{label}: {url}",
            0.95,
            4.65 + index * 0.47,
            11.5,
            0.35,
            12,
            TEAL,
        )
        run = shape.text_frame.paragraphs[0].runs[0]
        run.hyperlink.address = url
    _add_text(
        slide,
        "Los archivos finales se encuentran en la carpeta docs/ del proyecto de trabajo.",
        0.95,
        6.25,
        11.3,
        0.35,
        13,
        MUTED,
    )

    output = Path("docs/Entrega_4_Presentacion_Final.pptx")
    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output)
    return output


if __name__ == "__main__":
    print(f"Presentación generada: {build()}")
