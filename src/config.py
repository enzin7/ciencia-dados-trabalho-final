"""Configurações centrais do projeto (caminhos, fonte dos dados, parâmetros)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DADOS_RAW = ROOT / "dados" / "raw"
DADOS_PROC = ROOT / "dados" / "processed"
MODELOS = ROOT / "modelos"
OUTPUTS = ROOT / "outputs"

# Fonte: repositório público leeofernandes1980/brasileirao-dataset.
# O commit é fixado para garantir reprodutibilidade (o repo é atualizado a cada rodada).
REPO = "leeofernandes1980/brasileirao-dataset"
COMMIT = "aa58fee1d103abbf1a472781ec8574cb9a7a87d0"
BASE_URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"

ARQUIVOS = {
    "partidas": "campeonato-brasileiro-full.csv",
    "estatisticas": "campeonato-brasileiro-estatisticas-full.csv",
}

# Divisão temporal treino/teste (por temporada)
TEMPORADA_INICIO = 2004      # 2003 é usada só como "aquecimento" do Elo/forma
TEMPORADA_FIM_TREINO = 2019  # treino: 2004–2019 | teste: 2020–2023

SEED = 42

for _p in (DADOS_RAW, DADOS_PROC, MODELOS, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)
