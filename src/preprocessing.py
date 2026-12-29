import numpy as np
import pandas as pd

RENAME = {
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "failure",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Seleciona as colunas úteis e cria as features físicas."""
    # Mantém só as colunas de RENAME: IDs e tipos de falha ficam de fora
    out = df[[c for c in RENAME if c in df.columns]].rename(columns=RENAME)

    # L < M < H é uma ordem de qualidade
    out["type"] = out["type"].map({"L": 0, "M": 1, "H": 2})

    out["power_w"] = out["torque_nm"] * out["speed_rpm"] * 2 * np.pi / 60
    out["temp_diff_k"] = out["process_temp_k"] - out["air_temp_k"]
    out["wear_torque"] = out["tool_wear_min"] * out["torque_nm"]
    return out