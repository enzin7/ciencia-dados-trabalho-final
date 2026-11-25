"""Limpeza e engenharia de features reutilizáveis (notebooks + predict.py).

Todas as features de uma partida são calculadas APENAS com jogos anteriores a ela,
evitando vazamento de informação (data leakage).
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Limpeza
# ----------------------------------------------------------------------------
RENOMEAR = {
    "ID": "id",
    "rodata": "rodada",
    "mandante_Placar": "gols_mandante",
    "visitante_Placar": "gols_visitante",
    "mandante_Estado": "estado_mandante",
    "visitante_Estado": "estado_visitante",
}

CLASSES = ["M", "E", "V"]  # vitória do Mandante, Empate, vitória do Visitante


def limpar_partidas(df: pd.DataFrame) -> pd.DataFrame:
    """Padroniza colunas, tipos, temporada e cria a variável alvo `resultado`."""
    df = df.rename(columns=RENOMEAR).copy()

    # Colunas com >50% de ausentes e só preenchidas a partir de 2014 -> descartadas
    df = df.drop(columns=["formacao_mandante", "formacao_visitante",
                          "tecnico_mandante", "tecnico_visitante"], errors="ignore")

    for c in ["mandante", "visitante", "vencedor", "arena",
              "estado_mandante", "estado_visitante"]:
        df[c] = df[c].astype(str).str.strip()

    df["data_hora"] = pd.to_datetime(df["data"] + " " + df["hora"],
                                     format="%d/%m/%Y %H:%M", errors="coerce")
    df = df.drop(columns=["data", "hora"])

    # Temporada: o Brasileirão 2020 terminou em fev/2021 (pandemia).
    # Jogos de jan/fev pertencem à temporada do ano anterior.
    ano = df["data_hora"].dt.year
    df["temporada"] = np.where(df["data_hora"].dt.month <= 2, ano - 1, ano).astype(int)

    df["gols_mandante"] = df["gols_mandante"].astype(int)
    df["gols_visitante"] = df["gols_visitante"].astype(int)

    df["resultado"] = np.select(
        [df.gols_mandante > df.gols_visitante, df.gols_mandante == df.gols_visitante],
        ["M", "E"], default="V")

    df = df.drop_duplicates(subset=["data_hora", "mandante", "visitante"])
    df = df.sort_values(["data_hora", "id"]).reset_index(drop=True)
    return df


# ----------------------------------------------------------------------------
# Estado da liga (Elo + forma recente), atualizado jogo a jogo
# ----------------------------------------------------------------------------
class EstadoLiga:
    """Mantém Elo e histórico recente de cada clube.

    Parâmetros do Elo:
        k: fator de atualização
        vantagem_casa: pontos de Elo somados ao mandante no cálculo da expectativa
        regressao: fração do Elo que volta à média (1500) na virada de temporada
        elo_novo: Elo inicial de clubes que ainda não apareceram (promovidos)
    """

    def __init__(self, k=20.0, vantagem_casa=60.0, regressao=1 / 3,
                 elo_novo=1450.0, janela=5):
        self.k, self.hfa, self.reg, self.elo_novo, self.janela = (
            k, vantagem_casa, regressao, elo_novo, janela)
        self.elo: dict[str, float] = {}
        self.ultimos = defaultdict(lambda: deque(maxlen=janela))       # (pts, gp, gc)
        self.ultimos_casa = defaultdict(lambda: deque(maxlen=janela))  # pts em casa
        self.ultimos_fora = defaultdict(lambda: deque(maxlen=janela))  # pts fora
        self.temp = defaultdict(lambda: [0, 0, 0])                     # pts, jogos, saldo
        self.temporada_atual: int | None = None

    # -- auxiliares -----------------------------------------------------------
    def _elo(self, clube):
        return self.elo.get(clube, self.elo_novo)

    def _nova_temporada(self, temporada):
        if self.temporada_atual is not None and temporada != self.temporada_atual:
            for c in self.elo:
                self.elo[c] = 1500 + (1 - self.reg) * (self.elo[c] - 1500)
            self.temp.clear()
        self.temporada_atual = temporada

    @staticmethod
    def _media(seq, idx=None):
        if not seq:
            return np.nan
        vals = [s[idx] for s in seq] if idx is not None else list(seq)
        return float(np.mean(vals))

    # -- API pública ----------------------------------------------------------
    def features(self, mandante: str, visitante: str, rodada: int,
                 mesmo_estado: bool, temporada: int | None = None) -> dict:
        """Features da partida usando somente o que se sabe ANTES dela."""
        if temporada is not None:
            self._nova_temporada(temporada)
        em, ev = self._elo(mandante), self._elo(visitante)
        tm, tv = self.temp[mandante], self.temp[visitante]
        f = {
            "elo_mandante": em,
            "elo_visitante": ev,
            "elo_diff": em + self.hfa - ev,
            "m_pts_ult5": self._media(self.ultimos[mandante], 0),
            "m_gp_ult5": self._media(self.ultimos[mandante], 1),
            "m_gc_ult5": self._media(self.ultimos[mandante], 2),
            "v_pts_ult5": self._media(self.ultimos[visitante], 0),
            "v_gp_ult5": self._media(self.ultimos[visitante], 1),
            "v_gc_ult5": self._media(self.ultimos[visitante], 2),
            "m_pts_casa_ult5": self._media(self.ultimos_casa[mandante]),
            "v_pts_fora_ult5": self._media(self.ultimos_fora[visitante]),
            "m_ppg_temp": tm[0] / tm[1] if tm[1] else np.nan,
            "v_ppg_temp": tv[0] / tv[1] if tv[1] else np.nan,
            "m_saldo_pj_temp": tm[2] / tm[1] if tm[1] else np.nan,
            "v_saldo_pj_temp": tv[2] / tv[1] if tv[1] else np.nan,
            "rodada": rodada,
            "mesmo_estado": int(mesmo_estado),
        }
        f["diff_pts_ult5"] = f["m_pts_ult5"] - f["v_pts_ult5"]
        f["diff_ppg_temp"] = f["m_ppg_temp"] - f["v_ppg_temp"]
        return f

    def atualizar(self, mandante, visitante, gm, gv):
        """Atualiza o estado após o resultado ser conhecido."""
        em, ev = self._elo(mandante), self._elo(visitante)
        esperado_m = 1 / (1 + 10 ** ((ev - (em + self.hfa)) / 400))
        real_m = 1.0 if gm > gv else 0.5 if gm == gv else 0.0
        # multiplicador pela margem de gols (padrão World Football Elo)
        margem = abs(gm - gv)
        mult = 1 if margem <= 1 else 1.5 if margem == 2 else (11 + margem) / 8
        delta = self.k * mult * (real_m - esperado_m)
        self.elo[mandante] = em + delta
        self.elo[visitante] = ev - delta

        pm = 3 if gm > gv else 1 if gm == gv else 0
        pv = 3 if gv > gm else 1 if gm == gv else 0
        self.ultimos[mandante].append((pm, gm, gv))
        self.ultimos[visitante].append((pv, gv, gm))
        self.ultimos_casa[mandante].append(pm)
        self.ultimos_fora[visitante].append(pv)
        for clube, p, s in ((mandante, pm, gm - gv), (visitante, pv, gv - gm)):
            self.temp[clube][0] += p
            self.temp[clube][1] += 1
            self.temp[clube][2] += s


FEATURES = [
    "elo_mandante", "elo_visitante", "elo_diff",
    "m_pts_ult5", "m_gp_ult5", "m_gc_ult5",
    "v_pts_ult5", "v_gp_ult5", "v_gc_ult5",
    "m_pts_casa_ult5", "v_pts_fora_ult5",
    "m_ppg_temp", "v_ppg_temp", "m_saldo_pj_temp", "v_saldo_pj_temp",
    "diff_pts_ult5", "diff_ppg_temp",
    "rodada", "mesmo_estado",
]


def gerar_features(partidas: pd.DataFrame, estado: EstadoLiga | None = None):
    """Percorre as partidas em ordem cronológica gerando features pré-jogo.

    Retorna (DataFrame com features + colunas de identificação, estado final da liga).
    """
    estado = estado or EstadoLiga()
    linhas = []
    for r in partidas.itertuples(index=False):
        f = estado.features(r.mandante, r.visitante, r.rodada,
                            r.estado_mandante == r.estado_visitante, r.temporada)
        f.update(id=r.id, temporada=r.temporada, data_hora=r.data_hora,
                 mandante=r.mandante, visitante=r.visitante,
                 resultado=r.resultado)
        linhas.append(f)
        estado.atualizar(r.mandante, r.visitante, r.gols_mandante, r.gols_visitante)
    cols = ["id", "temporada", "data_hora", "mandante", "visitante"] + FEATURES + ["resultado"]
    return pd.DataFrame(linhas)[cols], estado
