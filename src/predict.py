from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing import build_features

MODELO = Path(__file__).resolve().parents[1] / "models" / "modelo.joblib"


def prever(dados: pd.DataFrame) -> pd.DataFrame:
    """Recebe leituras com as colunas originais e devolve pontuação e alarmes."""
    pacote = joblib.load(MODELO)
    X = build_features(dados)[pacote["features"]]
    pontuacao = pacote["modelo"].predict_proba(X)[:, 1]

    # Distância até o ponto de treino mais parecido em rotação e torque
    operacao = pacote["escala"].transform(X[["speed_rpm", "torque_nm"]])
    distancia = pacote["vizinhos"].kneighbors(operacao)[0][:, 0]

    return pd.DataFrame({"pontuacao": pontuacao,
                         "alarme": pontuacao >= pacote["limiar"],
                         "fora_do_padrao": distancia > 0.5},
                        index=dados.index)


if __name__ == "__main__":
    exemplo = pd.DataFrame({
        "Type": ["M", "L"],
        "Air temperature [K]": [300.0, 300.0],
        "Process temperature [K]": [310.0, 310.0],
        "Rotational speed [rpm]": [1500, 1350],
        "Torque [Nm]": [40.0, 70.0],
        "Tool wear [min]": [50, 200],
    })
    print(prever(exemplo))