from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.preprocessing import build_features

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "raw" / "ai4i2020.csv"
MODELO = RAIZ / "models" / "modelo.joblib"
LIMIAR = 0.3792   # escolhido por validação cruzada no notebook 04


def main():
    df = build_features(pd.read_csv(DADOS))
    X = df.drop(columns="failure")
    y = df["failure"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    modelo = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, class_weight="balanced",
        random_state=42, n_jobs=-1)
    modelo.fit(X_train, y_train)

    p = modelo.predict_proba(X_test)[:, 1]
    print("PR-AUC:", round(average_precision_score(y_test, p), 3))
    print(confusion_matrix(y_test, p >= LIMIAR))

    # Referência para detectar combinações que não existem no treino
    operacao = X_train[["speed_rpm", "torque_nm"]]
    escala = StandardScaler().fit(operacao)
    vizinhos = NearestNeighbors(n_neighbors=1).fit(escala.transform(operacao))

    joblib.dump({"modelo": modelo, "limiar": LIMIAR,
                 "features": list(X.columns),
                 "escala": escala, "vizinhos": vizinhos,
                 # Usados pelos gráficos do dashboard
                 "historico": df,
                 "teste": X_test.assign(failure=y_test, pontuacao=p)}, MODELO)
    print("Modelo salvo em", MODELO)


if __name__ == "__main__":
    main()