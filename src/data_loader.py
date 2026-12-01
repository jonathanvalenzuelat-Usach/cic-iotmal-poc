"""Carga y normaliza los datasets usados por el PoC.

Los cargadores conservan las columnas originales y agregan ``binary_label``:
0 representa tráfico benigno y 1 representa tráfico malicioso.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# Nombres semánticos usados por el código -> nombres originales del dataset.
# Tenerlos en un solo lugar evita repetir literales al validar el esquema.
IOT_MALWARE_COLUMNS = {
    "label": "MalwareFamily",
    "architecture": "Arch",
}


def load_iotmal(path: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    """Carga el archivo procesado de CIC-YNU-IoTMal y crea una etiqueta binaria.

    Args:
        path: Ruta a un archivo CSV o Parquet del dataset.
        max_rows: Máximo de filas a leer; útil para inspecciones rápidas.

    Returns:
        Copia en memoria de los registros, con la columna ``binary_label``.

    Raises:
        FileNotFoundError: Si la ruta no existe.
        ValueError: Si la extensión no corresponde a CSV o Parquet.
        KeyError: Si faltan las columnas de familia de malware o arquitectura.
    """
    # Acepta tanto texto como pathlib.Path para facilitar su uso desde scripts
    # y notebooks.
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo: {path}")

    # pandas permite limitar las filas directamente al leer CSV; para Parquet
    # se lee el archivo y luego se toma el prefijo solicitado.
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, nrows=max_rows)
    elif path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        if max_rows is not None:
            df = df.head(max_rows)
    else:
        raise ValueError("Se requiere un archivo CSV o Parquet.")

    # Verifica primero el esquema mínimo requerido para interpretar las filas.
    required = {IOT_MALWARE_COLUMNS["label"], IOT_MALWARE_COLUMNS["architecture"]}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"Faltan columnas requeridas: {sorted(missing)}")

    # Normaliza mayúsculas y espacios de la familia antes de convertirla a
    # una etiqueta: Benign -> 0; cualquier otra familia -> 1.
    df["binary_label"] = (df["MalwareFamily"].str.strip().str.lower() != "benign").astype(int)
    return df


def load_cic_ids2017(paths: list[str | Path]) -> pd.DataFrame:
    """Une CSV de CIC-IDS2017 y agrega una etiqueta binaria normalizada.

    Cada archivo debe incluir una columna ``Label`` (se acepta cualquier
    combinación de mayúsculas/minúsculas y espacios alrededor del nombre).
    ``Benign`` se convierte en 0; el resto de las etiquetas, en 1.
    """
    # Se acumulan los archivos antes de concatenarlos para conservar sus filas
    # en un único DataFrame y reiniciar el índice.
    frames = []
    for item in paths:
        path = Path(item)
        frame = pd.read_csv(path)

        # Los CSV del dataset pueden variar en mayúsculas o espacios del
        # encabezado; localizarlo sin distinguirlos permite normalizarlo.
        label_column = next((column for column in frame.columns if column.strip().lower() == "label"), None)
        if label_column is None:
            raise KeyError(f"No se encontró la etiqueta en {path}")
        frame = frame.rename(columns={label_column: "Label"})
        frames.append(frame)

    # ignore_index crea una numeración continua aunque cada CSV tuviera su
    # propio índice. También se limpian espacios de todos los encabezados.
    df = pd.concat(frames, ignore_index=True)
    df.columns = df.columns.str.strip()

    # Colapsa las distintas clases de ataque en el problema binario del PoC.
    df["binary_label"] = (df["Label"].str.strip().str.lower() != "benign").astype(int)
    return df


def sample_cic_ids2017(
    paths: list[str | Path],
    samples_per_class: int = 10_000,
    chunksize: int = 50_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Obtiene una muestra binaria balanceada de los CSV de MachineLearningCVE.

    Lee los archivos por bloques y mantiene una muestra uniforme por clase,
    evitando cargar en memoria todos los CSV de CIC-IDS2017. Se excluyen
    identificadores, direcciones IP y marcas de tiempo; las columnas restantes
    se convierten a valores numéricos y los datos no válidos pasan a NaN.
    """
    if samples_per_class < 1 or chunksize < 1:
        raise ValueError("samples_per_class y chunksize deben ser positivos.")
    if not paths:
        raise ValueError("Se requiere al menos un CSV de CIC-IDS2017.")

    paths = [Path(path) for path in paths]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"No existe el CSV de CIC-IDS2017: {path}")

    excluded = {"flow id", "source ip", "destination ip", "timestamp", "label"}
    feature_columns: list[str] | None = None
    label_column: str | None = None
    source_columns_by_path: dict[Path, dict[str, str]] = {}

    # Lee solo los encabezados primero para validar que todos los días tengan
    # el mismo esquema, sin cargar los datos completos.
    for path in paths:
        raw_columns = list(pd.read_csv(path, nrows=0).columns)
        normalized = [str(column).strip() for column in raw_columns]
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"Hay nombres de columnas duplicados en {path}.")
        current_sources = dict(zip(normalized, raw_columns))
        current_label = next(
            (column for column in normalized if column.lower() == "label"),
            None,
        )
        if current_label is None:
            raise KeyError(f"No se encontró la columna Label en {path}.")
        current_features = [
            column for column in normalized if column.lower() not in excluded
        ]
        if feature_columns is None:
            feature_columns = current_features
            label_column = current_label
            source_columns_by_path[path] = current_sources
        elif set(current_features) != set(feature_columns) or current_label != label_column:
            raise ValueError(f"El esquema de {path} no coincide con los otros CSV.")
        else:
            source_columns_by_path[path] = current_sources

    if feature_columns is None or label_column is None:
        raise ValueError("No se pudo determinar el esquema de CIC-IDS2017.")
    rng = np.random.default_rng(random_state)
    reservoirs: dict[int, pd.DataFrame | None] = {0: None, 1: None}
    reservoir_keys: dict[int, np.ndarray] = {
        0: np.empty(0, dtype=float),
        1: np.empty(0, dtype=float),
    }
    total_rows = {0: 0, 1: 0}

    # Cada fila recibe una clave aleatoria; retener las claves más pequeñas
    # produce una muestra uniforme y acotada en memoria al procesar todos los
    # archivos y bloques.
    for path in paths:
        use_columns = [
            source_columns_by_path[path][column]
            for column in [*feature_columns, label_column]
        ]
        for chunk in pd.read_csv(
            path,
            usecols=use_columns,
            chunksize=chunksize,
            low_memory=False,
        ):
            chunk.columns = chunk.columns.str.strip()
            labels = chunk[label_column].astype("string").str.strip().str.lower()
            valid = labels.notna()
            chunk = chunk.loc[valid]
            binary_labels = (labels.loc[valid] != "benign").astype("int8")

            for class_label in (0, 1):
                class_rows = chunk.loc[
                    binary_labels == class_label, feature_columns
                ].copy()
                if class_rows.empty:
                    continue
                total_rows[class_label] += len(class_rows)
                for column in feature_columns:
                    class_rows[column] = pd.to_numeric(
                        class_rows[column], errors="coerce"
                    )
                class_rows = class_rows.replace([np.inf, -np.inf], np.nan)

                keys = rng.random(len(class_rows))
                reservoir = reservoirs[class_label]
                if reservoir is None:
                    combined_rows = class_rows.reset_index(drop=True)
                    combined_keys = keys
                else:
                    combined_rows = pd.concat(
                        [reservoir, class_rows], ignore_index=True
                    )
                    combined_keys = np.concatenate(
                        [reservoir_keys[class_label], keys]
                    )

                if len(combined_rows) > samples_per_class:
                    selected = np.argpartition(
                        combined_keys, samples_per_class - 1
                    )[:samples_per_class]
                    combined_rows = combined_rows.iloc[selected].reset_index(drop=True)
                    combined_keys = combined_keys[selected]
                reservoirs[class_label] = combined_rows
                reservoir_keys[class_label] = combined_keys

    available = [
        len(reservoirs[label]) if reservoirs[label] is not None else 0
        for label in (0, 1)
    ]
    sample_size = min(available)
    if sample_size == 0:
        raise ValueError("CIC-IDS2017 debe contener filas benignas y maliciosas.")

    # Recorta ambas clases al tamaño menor para mantener el balance del muestreo.
    sampled = []
    for class_label in (0, 1):
        class_rows = reservoirs[class_label]
        if class_rows is None:
            raise RuntimeError("No se inicializó la muestra de una clase de CIC-IDS2017.")
        class_rows = class_rows.iloc[:sample_size].copy()
        class_rows["binary_label"] = class_label
        sampled.append(class_rows)
    result = pd.concat(sampled, ignore_index=True)
    result = result.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # Descarta variables sin ningún dato numérico en la muestra seleccionada.
    usable_features = [
        column for column in feature_columns if result[column].notna().any()
    ]
    if not usable_features:
        raise ValueError("No hay variables numéricas utilizables en CIC-IDS2017.")
    result = result[usable_features + ["binary_label"]]
    result.attrs["source_rows_by_class"] = total_rows
    result.attrs["sample_rows_per_class"] = sample_size
    return result
