"""
Pontos críticos por densidade: DBSCAN e HDBSCAN sobre os eventos bruscos.

Por que além do H3? O H3 responde "qual a taxa de risco de cada pedaço fixo do mapa"
(bom para precificar e comparar regiões). O DBSCAN responde "onde os eventos se
amontoam", sem grade: um cruzamento perigoso que cai na borda de dois hexágonos vira um
cluster só, com o formato real. Os dois se complementam.

* DBSCAN (eps fixo): métrica haversine sobre lat/lon em radianos; eps = 120 m.
  O eps é escolhido no "joelho" do gráfico de k-distância (distância até o k-ésimo vizinho).
* HDBSCAN: não precisa de eps; acha clusters de densidades diferentes (centro x periferia)
  e dá uma "probabilidade" de cada ponto pertencer ao cluster.
Ponto com rótulo -1 = ruído (evento isolado, não forma ponto crítico).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.neighbors import NearestNeighbors

from .geo import RAIO_TERRA_M, haversine_m

TIPOS = ("freada_brusca", "arrancada_brusca")
EPS_M = 120.0
MIN_AMOSTRAS = 6


def k_distancia(ev: pd.DataFrame, k: int = MIN_AMOSTRAS) -> np.ndarray:
    """Distância (m) de cada evento até o k-ésimo vizinho, ordenada (para escolher o eps)."""
    X = np.radians(ev[["lat", "lon"]].to_numpy())
    if len(X) < 2:
        return np.zeros(len(X))
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(X)), metric="haversine").fit(X)
    d, _ = nn.kneighbors(X)
    return np.sort(d[:, -1] * RAIO_TERRA_M)


def agrupar_eventos(ev: pd.DataFrame, metodo: str = "dbscan", eps_m: float = EPS_M,
                    min_amostras: int = MIN_AMOSTRAS) -> pd.DataFrame:
    e = ev[ev["tipo"].isin(TIPOS)].copy()
    if len(e) < min_amostras:                      # poucos eventos: nenhum ponto crítico possível
        return e.assign(prob_cluster=0.0, cluster=-1, metodo=metodo)
    X = np.radians(e[["lat", "lon"]].to_numpy())
    # ajusta numa ordem fixa (lat, lon) e devolve na ordem original: o HDBSCAN desempata distâncias
    # iguais pela ordem das linhas (ver README, etapa 8)
    ordem = np.lexsort((X[:, 1], X[:, 0]))
    volta = np.argsort(ordem)
    X = X[ordem]
    if metodo == "dbscan":
        modelo = DBSCAN(eps=eps_m / RAIO_TERRA_M, min_samples=min_amostras,
                        metric="haversine", algorithm="ball_tree").fit(X)
        e["prob_cluster"] = np.where(modelo.labels_[volta] >= 0, 1.0, 0.0)
    elif metodo == "hdbscan":
        modelo = HDBSCAN(min_cluster_size=min_amostras, metric="haversine", copy=True).fit(X)
        e["prob_cluster"] = modelo.probabilities_[volta]
    else:
        raise ValueError("metodo deve ser 'dbscan' ou 'hdbscan'")
    e["cluster"] = modelo.labels_[volta]
    e["metodo"] = metodo
    return e


def resumo_clusters(e: pd.DataFrame, viagens_pontos: pd.DataFrame | None = None) -> pd.DataFrame:
    """Uma linha por ponto crítico: centro, raio, nº de eventos, veículos e horários."""
    c = e[e["cluster"] >= 0]
    if c.empty:
        return pd.DataFrame(columns=["cluster", "metodo", "eventos", "freadas", "veiculos", "lat", "lon",
                                     "vel_media_kmh", "raio_p90_m"])
    r = c.groupby("cluster").agg(
        metodo=("metodo", "first"), eventos=("tipo", "size"),
        freadas=("tipo", lambda s: (s == "freada_brusca").sum()),
        veiculos=("veiculo_id", "nunique"),
        lat=("lat", "median"), lon=("lon", "median"),
        vel_media_kmh=("velocidade_kmh", "mean"))
    raios = []
    for k, g in c.groupby("cluster"):
        d = haversine_m(r.loc[k, "lat"], r.loc[k, "lon"], g["lat"].to_numpy(), g["lon"].to_numpy())
        raios.append(float(np.percentile(d, 90)))
    r["raio_p90_m"] = raios
    return r.sort_values("eventos", ascending=False).reset_index()


def comparar_com_h3(clusters: pd.DataFrame, zonas: pd.DataFrame, raio_m: float = 300.0) -> float:
    """% dos pontos críticos que caem perto de um hexágono de risco alto (concordância)."""
    if clusters.empty:
        return float("nan")
    altos = zonas[zonas["nivel"] == "alto"]
    ok = [(haversine_m(r.lat, r.lon, altos["lat"].to_numpy(), altos["lon"].to_numpy()) <= raio_m).any()
          for r in clusters.itertuples()]
    return 100 * float(np.mean(ok))
