"""
Score de risco por motorista (0 = menor risco da frota, 100 = maior).

Indicadores (por motorista, com toda a quilometragem do período):
  comportamento: frenagens bruscas/100 km, arrancadas bruscas/100 km, % do tempo em excesso
  exposição:     % de km à noite, % de km em zonas de risco H3
Cada indicador vira percentil dentro da frota (robusto a escala e outliers), e as taxas
por 100 km passam antes por encolhimento bayesiano (quem rodou pouco é puxado para a média).
score = 100 * (0,75 * comportamento + 0,25 * exposição)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PESO_COMPORTAMENTO, PESOS_COMPORTAMENTO, PESOS_EXPOSICAO

KM_CREDIBILIDADE = 150.0   # "peso" da média da frota, em km


def _encolher(eventos, km, k=KM_CREDIBILIDADE):
    taxa_frota = eventos.sum() / km.sum()
    return 100 * (eventos + k * taxa_frota) / (km + k)


def pontuar(g: pd.DataFrame) -> pd.DataFrame:
    """Percentis dos indicadores -> subíndices -> score 0-100 (usado também na validação com sinistros)."""
    g = g.copy()
    pct = lambda c: g[c].rank(pct=True)
    g["sub_comportamento"] = sum(w * pct(c) for c, w in PESOS_COMPORTAMENTO.items())
    g["sub_exposicao"] = sum(w * pct(c) for c, w in PESOS_EXPOSICAO.items())
    g["score_risco"] = (100 * (PESO_COMPORTAMENTO * g["sub_comportamento"]
                               + (1 - PESO_COMPORTAMENTO) * g["sub_exposicao"])).round(1)
    return g


def score_motoristas(viagens: pd.DataFrame, km_zona: pd.Series) -> pd.DataFrame:
    g = viagens.groupby("motorista_id").agg(
        viagens=("viagem_id", "count"), km=("km", "sum"),
        horas=("duracao_min", lambda s: s.sum() / 60),
        freadas=("n_freada_brusca", "sum"), arrancadas=("n_arrancada_brusca", "sum"),
        seg_excesso=("seg_excesso", "sum"), km_noturno=("km_noturno", "sum"))
    g["freadas_100km"] = _encolher(g["freadas"], g["km"])
    g["arrancadas_100km"] = _encolher(g["arrancadas"], g["km"])
    g["pct_tempo_excesso"] = 100 * g["seg_excesso"] / (g["horas"] * 3600)
    g["pct_km_noturno"] = 100 * g["km_noturno"] / g["km"]
    g["pct_km_zona_risco"] = 100 * km_zona.reindex(g.index).fillna(0) / g["km"]

    g = pontuar(g)
    g["faixa"] = pd.cut(g["score_risco"], [-1, 40, 70, 101], labels=["baixo", "moderado", "alto"])
    g["confiabilidade"] = np.where(g["km"] >= 300, "alta", np.where(g["km"] >= 100, "media", "baixa"))
    return g.sort_values("score_risco", ascending=False).reset_index()
