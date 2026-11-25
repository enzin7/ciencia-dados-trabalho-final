# Dados

## Origem

| Item | Valor |
|---|---|
| Repositório | <https://github.com/leeofernandes1980/brasileirao-dataset> |
| Commit usado (fixado) | [`aa58fee1d103abbf1a472781ec8574cb9a7a87d0`](https://github.com/leeofernandes1980/brasileirao-dataset/tree/aa58fee1d103abbf1a472781ec8574cb9a7a87d0) |
| Fonte original (2003–2023) | Adão Duque — <https://github.com/adaoduque/Brasileirao_Dataset> |
| Data de acesso | 09/11/2026 |
| Arquivos usados | `campeonato-brasileiro-full.csv` (partidas) e `campeonato-brasileiro-estatisticas-full.csv` (estatísticas, só na EDA) |
| Período | Série A, temporadas 2003–2023 (8.405 partidas) |

Os CSVs são baixados automaticamente pelo notebook `01_coleta.ipynb` a partir de
`https://raw.githubusercontent.com/leeofernandes1980/brasileirao-dataset/<commit>/<arquivo>`.
O commit é fixado em `src/config.py` porque o repositório é atualizado a cada rodada;
assim, qualquer execução usa exatamente os mesmos dados.

## Licença

O repositório não traz um arquivo `LICENSE` explícito. Os dados são **resultados públicos de
partidas** (placares, datas, estádios, estatísticas de jogo), compilados de fontes abertas e
disponibilizados publicamente no GitHub para estudo. São usados aqui **apenas para fins
acadêmicos**, com atribuição aos autores acima. Os arquivos brutos não são redistribuídos
neste repositório (`dados/raw/` está no `.gitignore`).

## Estrutura

```
dados/
├── raw/         # CSVs originais (baixados pelo notebook 01, não versionados)
└── processed/
    ├── partidas_limpas.csv      # partidas padronizadas + temporada + resultado (notebook 02)
    └── dataset_modelagem.csv    # features pré-jogo + alvo, 2004–2023 (notebook 02)
```

## Dicionário — `campeonato-brasileiro-full.csv`

| Coluna original | Descrição |
|---|---|
| `ID` | ID da partida |
| `rodata` | Rodada |
| `data`, `hora` | Data (dd/mm/aaaa) e horário |
| `mandante`, `visitante` | Clubes |
| `formacao_*`, `tecnico_*` | Formação e técnico (só a partir de 2014/2015 — descartadas) |
| `vencedor` | Clube vencedor (`-` = empate) |
| `arena` | Estádio |
| `mandante_Placar`, `visitante_Placar` | Gols |
| `mandante_Estado`, `visitante_Estado` | UF dos clubes |

**Variável alvo (derivada):** `resultado` ∈ {`M` vitória do mandante, `E` empate, `V` vitória do visitante}.
