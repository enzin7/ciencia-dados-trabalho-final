from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DADOS_RAW = ROOT / "dados" / "raw"
DADOS_PROC = ROOT / "dados" / "processed"
MODELOS = ROOT / "modelos"
OUTPUTS = ROOT / "outputs"

# commit fixado: o repo de origem é atualizado a cada rodada
REPO = "leeofernandes1980/brasileirao-dataset"
COMMIT = "aa58fee1d103abbf1a472781ec8574cb9a7a87d0"
BASE_URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"

ARQUIVOS = {
    "partidas": "campeonato-brasileiro-full.csv",
    "estatisticas": "campeonato-brasileiro-estatisticas-full.csv",
}

TEMPORADA_INICIO = 2004
TEMPORADA_FIM_TREINO = 2019

SEED = 42

for _p in (DADOS_RAW, DADOS_PROC, MODELOS, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)
