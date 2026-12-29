import pandas as pd
import streamlit as st

from src.predict import prever
from src.preprocessing import build_features

COLUNAS = ["Type", "Air temperature [K]", "Process temperature [K]",
           "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]

st.set_page_config(page_title="Manutenção Preditiva", layout="wide")
st.title("Manutenção Preditiva com IA")
st.caption("Projeto de estudo com dados sintéticos (AI4I 2020, UCI). "
           "Não use para decisões em equipamentos reais.")

aba_maquina, aba_lote = st.tabs(["Uma máquina", "Várias máquinas (CSV)"])

with aba_maquina:
    entrada, saida = st.columns(2)

    with entrada:
        tipo = st.selectbox("Qualidade do produto", ["L", "M", "H"])
        ar = st.slider("Temperatura do ar [K]", 295.0, 305.0, 300.0, 0.1)
        processo = st.slider("Temperatura do processo [K]", 305.0, 314.0, 310.0, 0.1)
        rotacao = st.slider("Rotação [rpm]", 1160, 2890, 1500, 10)
        torque = st.slider("Torque [Nm]", 3.0, 77.0, 40.0, 0.5)
        desgaste = st.slider("Desgaste da ferramenta [min]", 0, 255, 50)

    leitura = pd.DataFrame(
        [[tipo, ar, processo, rotacao, torque, desgaste]], columns=COLUNAS)
    resultado = prever(leitura).iloc[0]
    features = build_features(leitura).iloc[0]

    with saida:
        if resultado["alarme"]:
            st.error("ALARME: programar inspeção")
        else:
            st.success("Sem alarme")
        st.metric("Pontuação de risco (0 a 1)", f"{resultado['pontuacao']:.2f}")
        st.metric("Potência", f"{features['power_w']:.0f} W")
        st.metric("Diferença de temperatura", f"{features['temp_diff_k']:.1f} K")
        st.metric("Desgaste x torque", f"{features['wear_torque']:.0f} min·Nm")
        st.caption("A pontuação ordena o risco. Não é a probabilidade de falha.")

with aba_lote:
    arquivo = st.file_uploader("Envie um CSV com as colunas originais", type="csv")
    if arquivo is not None:
        dados = pd.read_csv(arquivo)
        faltando = [c for c in COLUNAS if c not in dados.columns]
        if faltando:
            st.error(f"Colunas ausentes: {', '.join(faltando)}")
        else:
            tabela = dados.join(prever(dados)).sort_values(
                "pontuacao", ascending=False)
            c1, c2 = st.columns(2)
            c1.metric("Máquinas analisadas", len(tabela))
            c2.metric("Com alarme", int(tabela["alarme"].sum()))
            st.dataframe(tabela)
            st.download_button("Baixar resultado",
                               tabela.to_csv(index=False).encode("utf-8-sig"),
                               "resultado.csv", "text/csv")