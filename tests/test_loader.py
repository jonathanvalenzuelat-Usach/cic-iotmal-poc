import pandas as pd

from src.data_loader import load_iotmal


def test_iotmal_binary_label(tmp_path):
    frame = pd.DataFrame({
        "MalwareFamily": ["Benign", "Mirai"],
        "Arch": ["x86", "x86"],
        "Rate": [1.0, 2.0],
    })
    path = tmp_path / "pcap.csv"
    frame.to_csv(path, index=False)

    loaded = load_iotmal(path)
    assert loaded["binary_label"].tolist() == [0, 1]
