"""
Eventos de condução e métricas por viagem.

* Frenagem/arrancada brusca: derivada da velocidade do GPS entre pontos consecutivos
  (a cada ~2 s). Limiar de -3,5 m/s² e +3,2 m/s², acima de 20 km/h.
  Uma frenagem de ~2 s que começa no instante de uma amostra cai metade em cada intervalo
  de 2 s, e nenhum dos dois passa de -3,5. Por isso também conta como freada a média de
  dois intervalos seguidos <= -2,4 m/s², com cada um <= -1,8 m/s².
  Observação honesta: rastreadores comerciais medem isso no acelerômetro a 10-100 Hz;
  com GPS a 2 s, eventos muito curtos ainda escapam (o recall medido no gabarito mostra isso).
* Excesso de velocidade: velocidade > limite da via + 10% por pelo menos 6 s.
  O limite vem do map matching por HMM + Viterbi nas ruas do OpenStreetMap
  (malha_osm.map_matching_hmm), que escolhe a sequência de trechos mais provável para a
  viagem inteira usando distância, rumo e distância pela rua.
* Condução noturna: km rodados entre 22h e 5h (hora local).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FUSO_LOCAL
from .config import LIMIARES as L
from . import malha_osm


LACUNA_MAX_EPISODIO_S = 10      # buraco de sinal maior que isso encerra o episódio (não se sabe o que houve nele)


def _episodios(flag: np.ndarray, t: np.ndarray, grupo: np.ndarray, min_s: float):
    """Agrupa pontos consecutivos marcados em episódios; devolve (ini, fim) dos que duram >= min_s."""
    eps = []
    n = len(flag)
    i = 0
    while i < n:
        if flag[i]:
            j = i
            while (j + 1 < n and flag[j + 1] and grupo[j + 1] == grupo[i]
                   and t[j + 1] - t[j] <= LACUNA_MAX_EPISODIO_S):
                j += 1
            if t[j] - t[i] + 2 >= min_s:  # +2 s: o último ponto representa o intervalo seguinte
                eps.append((i, j))
            i = j + 1
        else:
            i += 1
    return eps


def detectar_eventos(pontos: pd.DataFrame, malha: malha_osm.MalhaOSM | None = None):
    """Retorna (pontos enriquecidos, tabela de eventos)."""
    malha = malha or malha_osm.padrao()
    p = pontos[pontos["viagem_id"].notna()].sort_values(["viagem_id", "t"]).copy()
    v = p["velocidade_kmh"].to_numpy() / 3.6
    t = p["t"].to_numpy()
    vid = p["viagem_id"].to_numpy()
    mesmo = np.concatenate([[False], vid[1:] == vid[:-1]])
    dt = np.concatenate([[np.nan], np.diff(t).astype(float)])
    dv = np.concatenate([[np.nan], np.diff(v)])
    acel = np.where(mesmo & (dt > 0) & (dt <= 4), dv / dt, np.nan)
    p["acel_ms2"] = acel
    v_ref = np.maximum(v, np.concatenate([[0], v[:-1]])) * 3.6

    limite, classe, dist_via = malha.map_matching_hmm(p["lat_suave"], p["lon_suave"], p["viagem_id"],
                                                       p["direcao"], p["velocidade_kmh"])
    p["limite_kmh"], p["classe_via"], p["dist_via_m"] = limite, classe, dist_via
    p["em_excesso"] = p["velocidade_kmh"] > p["limite_kmh"] * (1 + L.excesso_tolerancia)
    hora = p["ts"].dt.tz_convert(FUSO_LOCAL).dt.hour
    p["noturno"] = (hora >= L.noite_ini_h) | (hora < L.noite_fim_h)

    eventos = []
    a0 = np.nan_to_num(acel, nan=0)
    a_prox = np.concatenate([a0[1:], [0.0]])      # intervalo seguinte (NaN/0 se trocou de viagem)
    freada_partida = ((a0 + a_prox) / 2 <= L.freada_brusca_4s_ms2) & \
                     (a0 <= L.freada_brusca_parcial_ms2) & (a_prox <= L.freada_brusca_parcial_ms2)
    freada = (a0 <= L.freada_brusca_ms2) | freada_partida
    arranc = a0 >= L.arrancada_brusca_ms2
    rapido = v_ref >= L.vel_min_evento_kmh
    for tipo, flag in [("freada_brusca", freada & rapido), ("arrancada_brusca", arranc & rapido)]:
        for a, b in _episodios(flag, t, vid, 0):
            k = a + int(np.argmin(acel[a:b + 1]) if tipo == "freada_brusca" else np.argmax(acel[a:b + 1]))
            eventos.append((tipo, k, float(acel[k]), None))
    exc = p["em_excesso"].to_numpy()
    for a, b in _episodios(exc, t, vid, L.excesso_min_s):
        k = a + int(np.argmax(v[a:b + 1] * 3.6 - p["limite_kmh"].to_numpy()[a:b + 1]))
        eventos.append(("excesso_velocidade", k, None, float(t[b] - t[a] + 2)))

    linhas = []
    pr = p.reset_index(drop=True)
    for tipo, k, a, dur in eventos:
        r = pr.loc[k]
        linhas.append({
            "tipo": tipo, "viagem_id": r["viagem_id"], "veiculo_id": r["veiculo_id"],
            "motorista_id": r["motorista_id"], "ts": r["ts"], "t": int(r["t"]),
            "lat": r["lat_suave"], "lon": r["lon_suave"], "velocidade_kmh": r["velocidade_kmh"],
            "limite_kmh": r["limite_kmh"], "acel_ms2": a, "duracao_s": dur,
        })
    colunas = ["tipo", "viagem_id", "veiculo_id", "motorista_id", "ts", "t", "lat", "lon",
               "velocidade_kmh", "limite_kmh", "acel_ms2", "duracao_s"]
    ev = pd.DataFrame(linhas, columns=colunas).sort_values(["veiculo_id", "t"]).reset_index(drop=True)
    return p, ev


def metricas_viagem(p: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por viagem com distância, duração, velocidades e contagem de eventos."""
    p = p.copy()
    dt = p.groupby("viagem_id")["t"].diff().fillna(0).clip(upper=10)   # não conta lacuna como tempo em excesso
    p["seg_excesso"] = np.where(p["em_excesso"], dt, 0)
    p["km"] = p["dist_m"] / 1000
    p["km_noturno"] = np.where(p["noturno"], p["km"], 0)
    hora_local = p["ts"].dt.tz_convert(FUSO_LOCAL)
    p["hora_local"] = hora_local.dt.hour + hora_local.dt.minute / 60
    v = p.groupby("viagem_id").agg(
        veiculo_id=("veiculo_id", "first"), motorista_id=("motorista_id", "first"),
        inicio=("ts", "min"), fim=("ts", "max"), km=("km", "sum"),
        vel_max_kmh=("velocidade_kmh", lambda s: float(np.percentile(s, 99))),
        seg_excesso=("seg_excesso", "sum"), km_noturno=("km_noturno", "sum"),
        hora_inicio=("hora_local", "first"), n_pontos=("t", "size"),
        lat_ini=("lat_suave", "first"), lon_ini=("lon_suave", "first"),
        lat_fim=("lat_suave", "last"), lon_fim=("lon_suave", "last"),
    )
    v["duracao_min"] = (v["fim"] - v["inicio"]).dt.total_seconds() / 60
    v["vel_media_kmh"] = v["km"] / (v["duracao_min"] / 60).replace(0, np.nan)
    cont = ev.pivot_table(index="viagem_id", columns="tipo", values="t", aggfunc="count").fillna(0)
    for c in ["freada_brusca", "arrancada_brusca", "excesso_velocidade"]:
        v[f"n_{c}"] = cont[c] if c in cont else 0
    v = v.fillna({"n_freada_brusca": 0, "n_arrancada_brusca": 0, "n_excesso_velocidade": 0})
    v["pct_tempo_excesso"] = 100 * v["seg_excesso"] / (v["duracao_min"] * 60).replace(0, np.nan)
    v["freadas_100km"] = 100 * v["n_freada_brusca"] / v["km"].replace(0, np.nan)
    return v.reset_index()
