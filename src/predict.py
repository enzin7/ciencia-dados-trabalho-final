"""Previsão de novos jogos. Uso: python src/predict.py --mandante Flamengo --visitante Palmeiras"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DADOS_PROC, MODELOS
from src.features import EstadoLiga, gerar_features

ROTULOS = {"M": "vitória do mandante", "E": "empate", "V": "vitória do visitante"}


def carregar():
    pacote = joblib.load(MODELOS / "melhor_modelo.joblib")
    hist = pd.read_csv(DADOS_PROC / "partidas_limpas.csv", parse_dates=["data_hora"])
    _, estado = gerar_features(hist)
    return pacote, hist, estado


def prever(jogos: pd.DataFrame, pacote=None, hist=None, estado: EstadoLiga | None = None,
           nova_temporada: bool = False) -> pd.DataFrame:
    if pacote is None:
        pacote, hist, estado = carregar()
    clubes = set(hist.mandante) | set(hist.visitante)
    uf = pd.concat([hist[["mandante", "estado_mandante"]].set_axis(["clube", "uf"], axis=1),
                    hist[["visitante", "estado_visitante"]].set_axis(["clube", "uf"], axis=1)]
                   ).drop_duplicates("clube", keep="last").set_index("clube")["uf"]

    temporada = int(hist.temporada.max()) + (1 if nova_temporada else 0)
    linhas = []
    for j in jogos.itertuples(index=False):
        for c in (j.mandante, j.visitante):
            if c not in clubes:
                print(f"[aviso] '{c}' não está no histórico: usando Elo inicial de clube novo.",
                      file=sys.stderr)
        r = getattr(j, "rodada", None)
        rodada = int(r) if r is not None and pd.notna(r) else 19
        uf_m = getattr(j, "estado_mandante", None) or uf.get(j.mandante)
        uf_v = getattr(j, "estado_visitante", None) or uf.get(j.visitante)
        linhas.append(estado.features(j.mandante, j.visitante, rodada,
                                      uf_m is not None and uf_m == uf_v, temporada))
    X = pd.DataFrame(linhas)[pacote["features"]]

    modelo = pacote["modelo"]
    proba = modelo.predict_proba(X)
    out = jogos[["mandante", "visitante"]].copy().reset_index(drop=True)
    for i, c in enumerate(modelo.classes_):
        out[f"prob_{c}"] = proba[:, i].round(3)
    out["previsao"] = modelo.predict(X)
    out["descricao"] = out["previsao"].map(ROTULOS)
    return out


def main():
    ap = argparse.ArgumentParser(description="Previsão de resultado — Brasileirão Série A")
    ap.add_argument("--mandante")
    ap.add_argument("--visitante")
    ap.add_argument("--rodada", type=int, default=None)
    ap.add_argument("--csv", help="CSV com colunas mandante,visitante[,rodada]")
    ap.add_argument("--saida", help="caminho para salvar as previsões em CSV")
    ap.add_argument("--nova-temporada", action="store_true",
                    help="trata os jogos como de uma temporada posterior à última do histórico")
    a = ap.parse_args()

    if a.csv:
        jogos = pd.read_csv(a.csv)
    elif a.mandante and a.visitante:
        jogos = pd.DataFrame([{"mandante": a.mandante, "visitante": a.visitante,
                               "rodada": a.rodada}])
    else:
        ap.error("informe --csv ou --mandante e --visitante")

    pacote, hist, estado = carregar()
    res = prever(jogos, pacote, hist, estado, a.nova_temporada)
    print(f"Modelo: {pacote['nome']} | histórico até {hist.data_hora.max():%d/%m/%Y}\n")
    print(res.to_string(index=False))
    if a.saida:
        res.to_csv(a.saida, index=False)
        print(f"\nSalvo em {a.saida}")


if __name__ == "__main__":
    main()
