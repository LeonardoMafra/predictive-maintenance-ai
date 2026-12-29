import pandas as pd
import pytest

from src.predict import prever


@pytest.mark.parametrize("rotacao, torque, desgaste, coluna, esperado", [
    (1500, 40.0, 50, "alarme", False),         # operação normal
    (1350, 70.0, 200, "alarme", True),         # potência alta demais
    (1500, 40.0, 50, "fora_do_padrao", False),
    (1160, 3.0, 58, "fora_do_padrao", True),   # o caso que você encontrou
])
def test_prever(rotacao, torque, desgaste, coluna, esperado):
    leitura = pd.DataFrame({
        "Type": ["L"], "Air temperature [K]": [300.0],
        "Process temperature [K]": [310.0],
        "Rotational speed [rpm]": [rotacao], "Torque [Nm]": [torque],
        "Tool wear [min]": [desgaste],
    })
    assert prever(leitura)[coluna].iloc[0] == esperado