from pathlib import Path

import pandas as pd


IOT_MALWARE_COLUMNS = {
    "label": "MalwareFamily",
    "architecture": "Arch",
}


def load_iotmal(path: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    """Carga el PCAP procesado de CIC-YNU-IoTMal."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo: {path}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, nrows=max_rows)
    elif path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        if max_rows is not None:
            df = df.head(max_rows)
    else:
        raise ValueError("Se requiere un archivo CSV o Parquet.")

    required = {IOT_MALWARE_COLUMNS["label"], IOT_MALWARE_COLUMNS["architecture"]}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"Faltan columnas requeridas: {sorted(missing)}")

    df["binary_label"] = (df["MalwareFamily"].str.strip().str.lower() != "benign").astype(int)
    return df


def load_cic_ids2017(paths: list[str | Path]) -> pd.DataFrame:
    """Carga archivos de Machine Learning CSV y normaliza la etiqueta."""
    frames = []
    for item in paths:
        path = Path(item)
        frame = pd.read_csv(path)
        label_column = next((column for column in frame.columns if column.strip().lower() == "label"), None)
        if label_column is None:
            raise KeyError(f"No se encontró la etiqueta en {path}")
        frame = frame.rename(columns={label_column: "Label"})
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)
    df.columns = df.columns.str.strip()
    df["binary_label"] = (df["Label"].str.strip().str.lower() != "benign").astype(int)
    return df
