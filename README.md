# ⚽ Prevendo resultados do Brasileirão Série A com dados pré-jogo

Trabalho Final — **Ciência de Dados** · Prof. Iago Vargas · UNIUBE

| Autor | RA |
|---|---|
| Enzo Mota Torquette | 5175090 |
| Higor Marquez Chagas | 5174284 |

<!-- Se for dupla, adicione a segunda linha na tabela e convide a pessoa como colaboradora do repositório. -->

---

## 1. Problema

> **É possível prever o resultado de uma partida do Campeonato Brasileiro Série A
> — vitória do mandante (M), empate (E) ou vitória do visitante (V) — usando apenas
> informações disponíveis antes do jogo?**

Tarefa de **classificação multiclasse supervisionada**. As features descrevem a força e o
momento de cada clube *antes* da partida: rating **Elo**, forma nos últimos 5 jogos e
desempenho na temporada. Estatísticas do próprio jogo (chutes, posse etc.) **não** são usadas
no modelo, pois só existem depois do apito final (*data leakage*).

## 2. Dados

- **Fonte:** [`leeofernandes1980/brasileirao-dataset`](https://github.com/leeofernandes1980/brasileirao-dataset)
  (commit `aa58fee`), baseado no dataset de [Adão Duque](https://github.com/adaoduque/Brasileirao_Dataset).
- **Cobertura usada:** Série A 2003–2023 — 8.405 partidas, 45 clubes.
- **Licença:** sem arquivo de licença explícito; dados públicos de resultados esportivos,
  usados apenas para fins acadêmicos com atribuição. Detalhes em [`dados/README.md`](dados/README.md).
- **Acesso:** 09/11/2026. Os CSVs são baixados automaticamente pelo notebook 01.

**Por que este dataset?** É público, tem 21 temporadas com estrutura consistente, permite
uma tarefa de classificação clara e responde a uma pergunta de domínio interessante: *quão
previsível é o futebol brasileiro?*

## 3. Estrutura do repositório

```
├── README.md
├── requirements.txt
├── .gitignore
├── dados/
│   ├── README.md                 # origem, licença, dicionário
│   ├── raw/                      # CSVs brutos (baixados pelo notebook 01; não versionados)
│   └── processed/                # dados limpos + dataset de modelagem
├── notebooks/
│   ├── 01_coleta.ipynb
│   ├── 02_limpeza_preprocessamento.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_modelagem.ipynb
│   └── 05_avaliacao_conclusoes.ipynb
├── src/
│   ├── config.py                 # caminhos, URL/commit da fonte, split temporal
│   ├── coleta.py                 # download dos CSVs brutos
│   ├── features.py               # limpeza + Elo + forma recente (sem vazamento)
│   ├── predict.py                # carrega o modelo e prevê novos jogos
│   └── exemplo_novos_jogos.csv
├── modelos/                      # modelos serializados (joblib)
└── outputs/                      # gráficos e tabelas de métricas
```

## 4. Como reproduzir

### Opção A — Google Colab (sem instalar nada)

Clique e execute **Ambiente de execução → Executar tudo**. Cada notebook clona este repositório
e baixa os dados sozinho na primeira célula, então podem ser abertos em qualquer ordem
(o recomendado é seguir 01 → 05).

| Notebook | |
|---|---|
| 01 · Coleta | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/enzin7/ciencia-dados-trabalho-final/blob/main/notebooks/01_coleta.ipynb) |
| 02 · Limpeza e pré-processamento | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/enzin7/ciencia-dados-trabalho-final/blob/main/notebooks/02_limpeza_preprocessamento.ipynb) |
| 03 · EDA | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/enzin7/ciencia-dados-trabalho-final/blob/main/notebooks/03_eda.ipynb) |
| 04 · Modelagem | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/enzin7/ciencia-dados-trabalho-final/blob/main/notebooks/04_modelagem.ipynb) |
| 05 · Avaliação e conclusões | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/enzin7/ciencia-dados-trabalho-final/blob/main/notebooks/05_avaliacao_conclusoes.ipynb) |

Para rodar o pipeline inteiro + o script de predição numa única célula do Colab:

```python
!git clone -q https://github.com/enzin7/ciencia-dados-trabalho-final.git
%cd ciencia-dados-trabalho-final/notebooks
!jupyter nbconvert --to notebook --execute --inplace 01_coleta.ipynb 02_limpeza_preprocessamento.ipynb 03_eda.ipynb 04_modelagem.ipynb 05_avaliacao_conclusoes.ipynb
%cd ..
!python src/predict.py --mandante Flamengo --visitante Palmeiras
```

O Colab já vem com todas as dependências (pandas, scikit-learn, seaborn...).

### Opção B — Local

Requisitos: **Python 3.10+** e internet (para baixar os dados no notebook 01).

```bash
git clone https://github.com/enzin7/ciencia-dados-trabalho-final.git
cd ciencia-dados-trabalho-final

python -m venv venv
# Windows:  venv\Scripts\activate
# Linux/Mac: source venv/bin/activate

pip install -r requirements.txt
```

Execute os notebooks **na ordem** (01 → 05), pelo Jupyter:

```bash
jupyter notebook notebooks/
```

ou todos de uma vez pelo terminal:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_coleta.ipynb 02_limpeza_preprocessamento.ipynb 03_eda.ipynb 04_modelagem.ipynb 05_avaliacao_conclusoes.ipynb
cd ..
```

### Usando o modelo em novos jogos

```bash
# um jogo
python src/predict.py --mandante Flamengo --visitante Palmeiras

# vários jogos (CSV com colunas mandante,visitante[,rodada])
python src/predict.py --csv src/exemplo_novos_jogos.csv --saida outputs/previsoes.csv
```

Saída: probabilidade de cada resultado (`prob_M`, `prob_E`, `prob_V`) e a classe prevista.
O estado de cada clube (Elo, forma) é reconstruído a partir de `dados/processed/partidas_limpas.csv`.

## 5. Metodologia (resumo)

| Etapa | O que foi feito |
|---|---|
| Limpeza | Remoção de `formacao_*`/`tecnico_*` (>50% nulos, ausentes antes de 2014); correção da temporada 2020 (terminou em fev/2021); checagem de consistência placar × vencedor; goleadas mantidas (valores reais) |
| Features | Elo (K=20, +60 casa, regressão de 1/3 entre temporadas), médias dos últimos 5 jogos, pontos/saldo por jogo na temporada, diferenças, clássico estadual — **todas calculadas só com jogos anteriores** |
| Pré-processamento | Imputação pela mediana + `StandardScaler` dentro do `Pipeline` |
| Validação | **Split temporal**: treino 2004–2019 (6.333 jogos), teste 2020–2023 (1.520); `TimeSeriesSplit` (5 folds) + `GridSearchCV` no treino |
| Modelos | Baseline (sempre mandante), Regressão Logística, Random Forest, HistGradientBoosting (todos testados com e sem `class_weight="balanced"`) |
| Métrica de seleção | **F1-macro** (peso igual às 3 classes); também acurácia, precisão, recall e log loss |

## 6. Principais resultados (teste 2020–2023)

| Modelo | Acurácia | F1-macro | Log loss |
|---|---|---|---|
| Baseline (mandante sempre vence) | 0,455 | 0,208 | 19,66¹ |
| **Regressão Logística (balanceada) — escolhida na CV** | 0,436 | **0,403** | 1,063 |
| Random Forest (balanceada) | 0,443 | 0,393 | 1,065 |
| Gradient Boosting (balanceada) | 0,443 | 0,415 | 1,066 |
| Regressão Logística sem peso | **0,472** | 0,291 | **1,039** |

¹ O baseline dá probabilidade 1 a uma única classe, por isso o log loss explode.

- **Prever futebol é difícil:** os modelos superam o baseline, mas a margem é pequena —
  grande parte do resultado é imprevisível com dados pré-jogo públicos.
- **F1-macro quase dobra** em relação ao baseline (0,21 → 0,40): o modelo passa a reconhecer
  vitórias do visitante (recall 0,52), ao custo de ~2 p.p. de acurácia. Sem balanceamento, a
  logística supera o baseline em acurácia (47,2%), mas praticamente não prevê empates.
- **Diferença de Elo é a variável mais informativa**; a forma dos últimos 5 jogos é ruidosa e
  acrescenta pouco.
- **Empates são o ponto cego** (recall ≈0,20): sua frequência quase não depende da diferença de força.
- **A vantagem de jogar em casa caiu:** o mandante vencia ~50% até 2019 e ~45% de 2020 em diante
  (2020 foi sem público), o que gera *drift* entre treino e teste.

## 7. Limitações e trabalhos futuros

- Sem dados de escalação, lesões, odds de apostas, xG ou calendário (jogos no meio da semana).
- Parâmetros do Elo fixos — poderiam ser otimizados.
- O balanceamento de classes distorce as probabilidades (subestima o mandante em ~10 p.p.);
  calibrar com `CalibratedClassifierCV`.
- Testar modelos de placar (Poisson / Dixon-Coles).
- Incluir as temporadas 2024–2026 (disponíveis no *data lake* do repositório de origem).
