# Manutenção Preditiva com IA

Modelo de Machine Learning que identifica máquinas com risco de falha a partir
de leituras de sensores, com dashboard interativo em Streamlit.

![Visão geral do dashboard](reports/figures/dashboard.png)

**[Testar o dashboard online](https://predictive-maintenance-ai-st.streamlit.app/)**

> Projeto de estudo com dados **sintéticos**. Não use para decisões em
> equipamentos reais.

## Problema

Uma parada inesperada custa mais que uma inspeção desnecessária. O objetivo é
detectar o máximo de falhas sem gerar alarmes falsos demais.

## Resultados no conjunto de teste

Medidos em 2.000 registros que o modelo não viu no treino, com 68 falhas.

| Métrica | Valor |
|---|---|
| Falhas detectadas (recall) | 60 de 68 (88,2%) |
| Paradas sem aviso | 8 |
| Alarmes falsos | 40 |
| Precisão | 60,0% |
| PR-AUC | 0,873 |

## Comparação de modelos

Validação cruzada com 5 divisões, só nos dados de treino.

| Modelo | PR-AUC |
|---|---|
| Baseline | 0,034 |
| Regressão logística | 0,458 |
| **Random Forest (escolhido)** | 0,889 |
| Gradient Boosting | 0,890 |

## Decisões técnicas

- **PR-AUC e recall em vez de acurácia:** só 3,39% dos registros são falhas. Um
  modelo que nunca avisa nada teria 96,6% de acurácia.
- **Sem vazamento de dados:** as colunas com o tipo de falha ficaram fora do
  modelo, porque só são conhecidas depois que a falha acontece.
- **Features físicas:** potência, diferença de temperatura e desgaste x torque.
- **Limiar de 0,3792:** escolhido por validação cruzada, supondo que uma parada
  custe cerca de 15 inspeções. O Random Forest empata com o Gradient Boosting em
  PR-AUC e foi escolhido por ter o menor custo nesse cenário.
- **Aviso de extrapolação:** o dashboard sinaliza combinações de rotação e
  torque diferentes das vistas no treino.

![Torque x rotação](reports/figures/torque_x_rotacao.png)

## Dashboard

- **Visão geral:** indicadores, risco por máquina e mapa de operação.
- **Desempenho do modelo:** matriz de confusão e importância das variáveis.
- **Simulador:** cenários prontos e ajuste manual dos sensores.
- **Várias máquinas:** envio de CSV e download do resultado. Para testar, use
  `exemplos/maquinas_teste.csv`, com máquinas fictícias.

## Como executar

1. Baixe o [dataset AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
   e coloque `ai4i2020.csv` em `data/raw/`.
2. Na raiz do projeto, execute:

```bash
conda create -n predictive_maintenance python=3.11 -y
conda activate predictive_maintenance
pip install -r requirements-dev.txt
python -m src.train
python -m pytest
streamlit run app.py
```

## Estrutura

```
├── app.py                 Dashboard
├── src/
│   ├── preprocessing.py   Features
│   ├── train.py           Treino e avaliação
│   └── predict.py         Previsão
├── notebooks/             Exploração e escolha do modelo
├── tests/                 Testes automatizados
├── exemplos/              CSV fictício para demonstração
└── reports/figures/       Gráficos
```

## Limitações

- As falhas dos dados seguem regras conhecidas. Numa fábrica real, o desempenho
  tende a ser menor.
- Os dados não têm datas: o modelo aponta risco, mas não diz quando a falha vai
  ocorrer.
- A pontuação ordena o risco, mas não é a probabilidade de falha.
- O custo de 15 inspeções por parada é uma hipótese, não um dado medido.

## Dados

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset),
UCI Machine Learning Repository, licença CC BY 4.0.