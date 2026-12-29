import pandas as pd
import pytest

from src.preprocessing import build_features


def test_features():
    df = pd.DataFrame({
        "UDI": [1], "Type": ["M"],
        "Air temperature [K]": [300.0], "Process temperature [K]": [310.0],
        "Rotational speed [rpm]": [1500], "Torque [Nm]": [40.0],
        "Tool wear [min]": [50], "TWF": [0], "HDF": [0],
    })
    out = build_features(df)
    assert out["power_w"].iloc[0] == pytest.approx(6283.2, abs=0.1)
    assert out["temp_diff_k"].iloc[0] == pytest.approx(10)
    # IDs e tipos de falha não podem vazar para o modelo
    assert not {"UDI", "TWF", "HDF"} & set(out.columns)