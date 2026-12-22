"""
Viagens e paradas por detecção de stay points (Li et al., 2008).

Uma PARADA é um trecho em que o veículo fica dentro de um raio de 120 m por pelo menos
5 minutos. Semáforo e trânsito parado (menos de 5 min) não contam. VIAGEM é o que fica
entre duas paradas. Um buraco de sinal maior que 30 min também encerra a viagem.
A ignição não é usada na detecção (muitos rastreadores não a enviam); ela serve de
conferência.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LIMIARES as L
from .geo import haversine_m


def stay_points(lat, lon, t, raio_m=L.parada_raio_m, min_s=L.parada_min_s):
    """Retorna lista de (i_ini, i_fim) inclusivos de cada parada."""
    n = len(lat)
    paradas = []
    i = 0
    while i < n - 1:
        j = i + 1
        while j < n and haversine_m(lat[i], lon[i], lat[j], lon[j]) <= raio_m:
            j += 1
        if t[j - 1] - t[i] >= min_s:
            paradas.append((i, j - 1))
            i = j
        else:
            i += 1
    return paradas


def segmentar(silver: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Retorna (pontos com viagem_id/parada_id, tabela de paradas).
    """
    saida, paradas_rows = [], []
    for veic, sub in silver.groupby("veiculo_id", sort=False):
        sub = sub.sort_values("t").reset_index(drop=True)
        lat = sub["lat_suave"].to_numpy()
        lon = sub["lon_suave"].to_numpy()
        t = sub["t"].to_numpy()
        vel = sub["velocidade_kmh"].to_numpy() if "velocidade_kmh" in sub else np.zeros(len(sub))
        estado = np.full(len(sub), -1)           # -1 = em movimento
        for k, (a, b) in enumerate(stay_points(lat, lon, t)):
            # o raio da parada (120 m) engole a chegada e a saída; a parada fica só com o
            # trecho parado, e a frenagem de chegada e a arrancada de saída voltam para a viagem
            while a < b and vel[a] > 3:
                a += 1
            while b > a and vel[b] > 3:
                b -= 1
            estado[a:b + 1] = k
            paradas_rows.append({
                "parada_id": f"{veic}-P{k:04d}", "veiculo_id": veic,
                "motorista_id": sub.loc[a, "motorista_id"],
                "inicio": sub.loc[a, "ts"], "fim": sub.loc[b, "ts"],
                "duracao_min": (t[b] - t[a]) / 60,
                "lat": float(np.median(lat[a:b + 1])), "lon": float(np.median(lon[a:b + 1])),
                "pct_ignicao_desligada": float((sub.loc[a:b, "ignicao"] == 0).mean()),
            })
        # viagem = bloco contínuo em movimento; quebra em paradas e em lacunas longas
        movendo = estado == -1
        lacuna = np.concatenate([[True], np.diff(t) > L.lacuna_max_s])
        novo_bloco = movendo & (lacuna | np.concatenate([[True], ~movendo[:-1]]))
        bloco = np.cumsum(novo_bloco)
        sub["viagem_seq"] = np.where(movendo, bloco, -1)
        sub["parada_id"] = np.where(~movendo, [f"{veic}-P{k:04d}" for k in estado], None)
        saida.append(sub)

    pontos = pd.concat(saida, ignore_index=True)
    pontos["viagem_id"] = np.where(pontos["viagem_seq"] >= 0,
                                   pontos["veiculo_id"] + "-V" + pontos["viagem_seq"].astype(str).str.zfill(4),
                                   None)
    paradas = pd.DataFrame(paradas_rows)

    # descarta "viagens" curtas demais (manobra no pátio, deriva do GPS)
    mov = pontos[pontos["viagem_id"].notna()].copy()
    mov = mov.sort_values(["viagem_id", "t"])
    d = haversine_m(mov["lat_suave"].to_numpy()[:-1], mov["lon_suave"].to_numpy()[:-1],
                    mov["lat_suave"].to_numpy()[1:], mov["lon_suave"].to_numpy()[1:])
    mesmo = mov["viagem_id"].to_numpy()[:-1] == mov["viagem_id"].to_numpy()[1:]
    mov["dist_m"] = np.concatenate([[0.0], np.where(mesmo, d, 0.0)])
    resumo = mov.groupby("viagem_id").agg(dist_m=("dist_m", "sum"), t_ini=("t", "min"),
                                          t_fim=("t", "max"))
    validas = resumo[(resumo["dist_m"] >= 300) & (resumo["t_fim"] - resumo["t_ini"] >= 60)].index
    pontos.loc[~pontos["viagem_id"].isin(validas) & pontos["viagem_id"].notna(), "viagem_id"] = None
    pontos = pontos.merge(mov[["viagem_id", "t", "dist_m"]].drop_duplicates(["viagem_id", "t"]),
                          on=["viagem_id", "t"], how="left")
    pontos["dist_m"] = pontos["dist_m"].fillna(0.0)
    return pontos.drop(columns="viagem_seq"), paradas
