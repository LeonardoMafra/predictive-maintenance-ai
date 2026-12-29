from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.predict import MODELO, prever
from src.preprocessing import build_features

COLUNAS = ["Type", "Air temperature [K]", "Process temperature [K]",
           "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
LARANJA, AMARELO, VERDE, CINZA = "#e76624", "#fbb315", "#0aac23", "#5f6b7a"

# Resultados da validação cruzada (notebook 04)
PR_AUC = {"Baseline": 0.034, "Regressão logística": 0.458,
          "Random Forest": 0.889, "Gradient Boosting": 0.890}

NOMES = {"type": "Qualidade do produto", "air_temp_k": "Temperatura do ar",
         "process_temp_k": "Temperatura do processo", "speed_rpm": "Rotação",
         "torque_nm": "Torque", "tool_wear_min": "Desgaste", "power_w": "Potência",
         "temp_diff_k": "Dif. de temperatura", "wear_torque": "Desgaste x torque"}

# Opcional: coloque uma foto sua ou de banco gratuito neste caminho
CAPA = Path(__file__).parent / "assets" / "capa.jpg"

# ar, processo, rotação, torque, desgaste
CENARIOS = {
    "Operação normal": (300.0, 310.0, 1500, 40.0, 50),
    "Potência alta demais": (300.0, 310.0, 1350, 70.0, 100),
    "Ferramenta gasta": (300.0, 310.0, 1400, 58.0, 220),
    "Rotação alta, torque baixo": (300.0, 310.0, 2800, 6.0, 50),
}

st.set_page_config(page_title="Manutenção Preditiva", page_icon="⚙️", layout="wide")
st.markdown("<style>.block-container {padding-top: 2.5rem}</style>",
            unsafe_allow_html=True)


def status(pontuacao):
    """Atenção começa na metade do limiar (escolha visual, não validada)."""
    if pontuacao >= LIMIAR:
        return "Alarme"
    return "Atenção" if pontuacao >= LIMIAR / 2 else "Normal"


def pt(numero, casas=1):
    return f"{numero:.{casas}f}".replace(".", ",")


@st.cache_resource
def carregar_pacote():
    return joblib.load(MODELO)


def estilo(fig, titulo, altura=380):
    """Aplica o mesmo visual a todos os gráficos."""
    fig.update_layout(
        title=titulo, height=altura, margin=dict(l=10, r=10, t=80, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#2a323b", zeroline=False)
    return fig


def mapa_operacao(dados, titulo, maquina=None):
    """Torque x rotação, com a máquina selecionada em destaque."""
    fig = go.Figure()
    for valor, nome, cor, tamanho in [(0, "Sem falha", CINZA, 6),
                                      (1, "Falha", LARANJA, 8)]:
        d = dados[dados["failure"] == valor]
        fig.add_scatter(
            x=d["speed_rpm"], y=d["torque_nm"], mode="markers", name=nome,
            marker=dict(color=cor, size=tamanho, opacity=0.5 if valor == 0 else 0.9),
            hovertemplate="%{x} rpm<br>%{y} Nm<extra>" + nome + "</extra>")
    if maquina is not None:
        fig.add_scatter(
            x=[maquina["speed_rpm"]], y=[maquina["torque_nm"]], mode="markers",
            name="Máquina selecionada",
            marker=dict(color="white", size=18, symbol="star",
                        line=dict(color="#101418", width=2)),
            hovertemplate="%{x} rpm<br>%{y} Nm<extra>Máquina selecionada</extra>")
    fig.update_xaxes(title="Rotação [rpm]")
    fig.update_yaxes(title="Torque [Nm]")
    return estilo(fig, titulo, 430)


def barras(rotulos, valores, textos, titulo, destaque, horizontal=False):
    cores = [LARANJA if r in destaque else CINZA for r in rotulos]
    eixos = dict(x=valores, y=rotulos) if horizontal else dict(x=rotulos, y=valores)
    fig = go.Figure(go.Bar(
        **eixos, orientation="h" if horizontal else "v", text=textos,
        textposition="outside", cliponaxis=False, marker_color=cores, width=0.6,
        hovertemplate="%{text}<extra></extra>"))
    fig = estilo(fig, titulo)
    if horizontal:
        fig.update_xaxes(visible=False, range=[0, max(valores) * 1.2])
        fig.update_yaxes(autorange="reversed", showgrid=False)
    else:
        fig.update_yaxes(visible=False, range=[0, 115])
    return fig


def anel_risco(valor, altura=230):
    """Anel com a pontuação de risco no centro."""
    cor = {"Alarme": LARANJA, "Atenção": AMARELO, "Normal": VERDE}[status(valor)]
    fig = go.Figure(go.Pie(
        values=[valor, 1 - valor], hole=0.78, sort=False, direction="clockwise",
        marker_colors=[cor, "#2a323b"], textinfo="none", hoverinfo="skip"))
    fig.update_layout(
        height=altura, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        annotations=[
            dict(text=f"<b>{valor:.2f}</b>".replace(".", ","), x=0.5, y=0.56,
                 showarrow=False, font_size=38),
            dict(text="risco (0 a 1)", x=0.5, y=0.36, showarrow=False, font_size=13)])
    return fig


def matriz_confusao(vn, fp, fn, vp):
    fig = go.Figure(go.Heatmap(
        # A cor usa a proporção de cada linha, porque há poucas falhas
        z=[[vn / (vn + fp), fp / (vn + fp)], [fn / (fn + vp), vp / (fn + vp)]],
        x=["Sem alarme", "Alarme"], y=["Normal", "Falha"],
        text=[[f"{vn}<br>corretos", f"{fp}<br>alarmes falsos"],
              [f"{fn}<br>paradas sem aviso", f"{vp}<br>falhas detectadas"]],
        texttemplate="%{text}", textfont=dict(size=16, color="white"),
        colorscale=[[0, "#1a2430"], [1, "#1b64be"]], showscale=False,
        xgap=4, ygap=4, hoverinfo="skip"))
    fig = estilo(fig, "Matriz de confusão")
    fig.update_xaxes(title="Previsão do modelo")
    fig.update_yaxes(title="Situação real", autorange="reversed", showgrid=False)
    return fig


def aplicar_cenario(valores):
    for chave, valor in zip(["ar", "processo", "rotacao", "torque", "desgaste"], valores):
        st.session_state[chave] = valor


pacote = carregar_pacote()
LIMIAR, teste, historico = pacote["limiar"], pacote["teste"], pacote["historico"]

alarme = teste["pontuacao"] >= LIMIAR
falha = teste["failure"] == 1
vp, fp = int((alarme & falha).sum()), int((alarme & ~falha).sum())
fn, vn = int((~alarme & falha).sum()), int((~alarme & ~falha).sum())

with st.sidebar:
    st.title("⚙️ Manutenção Preditiva")
    st.caption("Central de monitoramento de risco de falha")
    pagina = st.radio("Menu", ["📊 Visão geral", "🎯 Desempenho do modelo",
                               "🎛️ Simulador", "📁 Várias máquinas"],
                      label_visibility="collapsed")
    st.divider()
    st.caption("Projeto de estudo com dados sintéticos: AI4I 2020 Predictive "
               "Maintenance Dataset, UCI (CC BY 4.0). Não use para decisões em "
               "equipamentos reais.")

if pagina == "📊 Visão geral":
    if CAPA.exists():
        st.image(str(CAPA), width="stretch")
    st.title("Central de Manutenção Preditiva")
    st.markdown("Identifica máquinas com risco de falha **antes** da parada, "
                "a partir de leituras de sensores.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Registros analisados", len(teste), border=True,
              help="Conjunto de teste, que o modelo não viu no treino.")
    k2.metric("Alarmes", vp + fp, border=True)
    k3.metric("Falhas detectadas", f"{vp} de {vp + fn}", border=True)
    k4.metric("Paradas sem aviso", fn, border=True)

    # Oito registros do teste, espalhados do maior ao menor risco
    amostra = [(teste["pontuacao"] - alvo).abs().idxmin()
               for alvo in [1, 0.8, 0.6, 0.42, 0.3, 0.2, 0.1, 0]]
    amostra = list(dict.fromkeys(amostra))

    detalhe, lista = st.columns([3, 2])
    with detalhe, st.container(border=True):
        escolhida = st.selectbox("Máquina", amostra,
                                 format_func=lambda i: f"Máquina {i}")
        m = teste.loc[escolhida]
        anel, sensores = st.columns([2, 3])
        anel.plotly_chart(anel_risco(m["pontuacao"]), key="anel_geral",
                          config={"displayModeBar": False})
        for coluna, texto, unidade, casas in [
                ("speed_rpm", "Rotação", "rpm", 0), ("torque_nm", "Torque", "Nm", 1),
                ("tool_wear_min", "Desgaste", "min", 0), ("power_w", "Potência", "W", 0)]:
            minimo, maximo = historico[coluna].min(), historico[coluna].max()
            sensores.progress(
                float((m[coluna] - minimo) / (maximo - minimo)),
                text=f"{texto}: **{pt(m[coluna], casas)} {unidade}**")
        sensores.caption("Barras: posição entre o mínimo e o máximo dos dados.")

    with lista, st.container(border=True):
        st.markdown("**Máquinas monitoradas**")
        icones = {"Alarme": "🟠 Alarme", "Atenção": "🟡 Atenção", "Normal": "🟢 Normal"}
        riscos = teste.loc[amostra, "pontuacao"]
        st.dataframe(
            pd.DataFrame({"Máquina": [f"Máquina {i}" for i in amostra],
                          "Risco": riscos.values,
                          "Status": [icones[status(r)] for r in riscos]}),
            hide_index=True, column_config={"Risco": st.column_config.ProgressColumn(
                min_value=0, max_value=1, format="%.2f")})
        st.caption("Amostra do teste com riscos variados. Cada registro é tratado "
                   "como uma máquina.")

    with st.container(border=True):
        st.plotly_chart(mapa_operacao(
            teste, "As falhas se concentram nos extremos de operação", m),
            key="mapa_geral")

elif pagina == "🎯 Desempenho do modelo":
    st.title("Desempenho do modelo")
    st.caption(f"Random Forest avaliado em {len(teste)} registros que ele não viu "
               "no treino.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recall", pt(100 * vp / (vp + fn)) + "%", border=True,
              help="De todas as falhas reais, quantas o modelo detectou.")
    k2.metric("Precisão", pt(100 * vp / (vp + fp)) + "%", border=True,
              help="De todos os alarmes, quantos eram falhas reais.")
    k3.metric("Alarmes falsos", fp, border=True, help="Inspeções desnecessárias.")
    k4.metric("Limiar de alarme", pt(LIMIAR, 2), border=True)

    esquerda, direita = st.columns(2)
    with esquerda, st.container(border=True):
        st.plotly_chart(matriz_confusao(vn, fp, fn, vp), key="matriz")
    with direita, st.container(border=True):
        importancia = pd.Series(pacote["modelo"].feature_importances_,
                                index=pacote["features"]).sort_values(ascending=False)
        st.plotly_chart(barras(
            [NOMES[c] for c in importancia.index], importancia.values,
            [pt(100 * v) + "%" for v in importancia],
            "Importância das variáveis", {NOMES[importancia.index[0]]},
            horizontal=True), key="importancia")

    esquerda, direita = st.columns(2)
    with esquerda, st.container(border=True):
        rotulos = ["até 3,5 kW", "3,5 a 5", "5 a 6,5", "6,5 a 8", "8 a 9", "acima de 9"]
        faixas = pd.cut(historico["power_w"],
                        [0, 3500, 5000, 6500, 8000, 9000, float("inf")], labels=rotulos)
        taxa = historico.groupby(faixas, observed=False)["failure"].mean() * 100
        st.plotly_chart(barras(rotulos, taxa, [pt(v) + "%" for v in taxa],
                               "Taxa de falha por faixa de potência",
                               {rotulos[0], rotulos[-1]}), key="potencia")
    with direita, st.container(border=True):
        st.plotly_chart(barras(
            list(PR_AUC), list(PR_AUC.values()), [pt(v, 3) for v in PR_AUC.values()],
            "Comparação de modelos (PR-AUC)", {"Random Forest"}, horizontal=True),
            key="modelos")

elif pagina == "🎛️ Simulador":
    st.title("Simulador")
    if "ar" not in st.session_state:
        aplicar_cenario(CENARIOS["Operação normal"])

    st.markdown("Escolha um cenário ou ajuste os controles.")
    for coluna, (nome, valores) in zip(st.columns(len(CENARIOS)), CENARIOS.items()):
        coluna.button(nome, on_click=aplicar_cenario, args=(valores,), width="stretch")

    controles, painel = st.columns([1, 2], gap="medium")
    with controles, st.container(border=True):
        tipo = st.selectbox("Qualidade do produto", ["L", "M", "H"])
        ar = st.slider("Temperatura do ar [K]", 295.0, 305.0, step=0.1, key="ar")
        processo = st.slider("Temperatura do processo [K]", 305.0, 314.0,
                             step=0.1, key="processo")
        rotacao = st.slider("Rotação [rpm]", 1160, 2890, step=10, key="rotacao")
        torque = st.slider("Torque [Nm]", 3.0, 77.0, step=0.5, key="torque")
        desgaste = st.slider("Desgaste da ferramenta [min]", 0, 255, key="desgaste")

    leitura = pd.DataFrame(
        [[tipo, ar, processo, rotacao, torque, desgaste]], columns=COLUNAS)
    resultado = prever(leitura).iloc[0]
    features = build_features(leitura).iloc[0]

    with painel:
        if resultado["alarme"]:
            st.error("ALARME: programar inspeção", icon="🚨")
        else:
            st.success("Sem alarme", icon="✅")
        if resultado["fora_do_padrao"]:
            st.warning("Combinação de rotação e torque diferente dos dados de "
                       "treino. A pontuação não é confiável.", icon="⚠️")

        with st.container(border=True):
            anel, valores = st.columns([2, 3], vertical_alignment="center")
            anel.plotly_chart(anel_risco(float(resultado["pontuacao"])),
                              key="anel_simulador", config={"displayModeBar": False})
            v1, v2 = valores.columns(2)
            v1.metric("Potência", pt(features["power_w"] / 1000) + " kW")
            v2.metric("Dif. de temperatura", pt(features["temp_diff_k"]) + " K")
            v1.metric("Desgaste x torque", f"{features['wear_torque']:.0f}",
                      help="Em min·Nm")
            v2.metric("Alarme a partir de", pt(LIMIAR, 2))
            valores.caption("A pontuação ordena o risco. Não é a probabilidade de falha.")
        with st.container(border=True):
            st.plotly_chart(mapa_operacao(teste, "Onde a máquina está operando", features),
                            key="mapa_simulador")

else:
    st.title("Várias máquinas")
    arquivo = st.file_uploader("Envie um CSV com as colunas originais", type="csv")
    if arquivo is None:
        st.info("Colunas necessárias: " + ", ".join(COLUNAS))
    else:
        dados = pd.read_csv(arquivo)
        faltando = [c for c in COLUNAS if c not in dados.columns]
        if faltando:
            st.error(f"Colunas ausentes: {', '.join(faltando)}")
        else:
            # Colunas do modelo primeiro, para aparecerem sem rolar a tabela
            tabela = prever(dados).join(dados).sort_values(
                "pontuacao", ascending=False)
            c1, c2, c3 = st.columns(3)
            c1.metric("Máquinas analisadas", len(tabela), border=True)
            c2.metric("Com alarme", int(tabela["alarme"].sum()), border=True)
            c3.metric("Fora do padrão de treino",
                      int(tabela["fora_do_padrao"].sum()), border=True)
            st.dataframe(tabela, hide_index=True, column_config={
                "pontuacao": st.column_config.ProgressColumn(
                    "Risco", min_value=0, max_value=1, format="%.2f"),
                "alarme": "Alarme", "fora_do_padrao": "Fora do padrão"})
            st.download_button("Baixar resultado",
                               tabela.to_csv(index=False).encode("utf-8-sig"),
                               "resultado.csv", "text/csv")