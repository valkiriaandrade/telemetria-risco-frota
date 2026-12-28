"""
Anomalias.

1) Viagens fora do padrão: Isolation Forest sobre atributos da viagem, incluindo o
   quanto o horário de início se afasta do horário típico DAQUELE motorista.
   O modelo não precisa de rótulo (não supervisionado); o gabarito só entra na avaliação.
2) Locais de parada: DBSCAN com métrica haversine agrupa as paradas em locais
   frequentes (depósitos, clientes). Parada que cai como ruído (-1) = local não habitual.
   HDBSCAN (sklearn.cluster.HDBSCAN) é a alternativa quando a densidade varia muito.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from .config import LIMIARES as L
from .geo import RAIO_TERRA_M

ATRIBUTOS = ["km", "duracao_min", "vel_media_kmh", "vel_max_kmh", "pct_tempo_excesso",
             "n_freada_brusca", "desvio_horario_h", "raridade_horario", "fim_em_local_raro"]


def _desvio_circular(h, ref):
    h = np.asarray(h, dtype=float)                  # numpy puro: evita tipos Arrow do pandas 3.x
    ref = np.asarray(ref, dtype=float)
    d = np.mod(np.abs(h - ref), 24)
    return np.minimum(d, 24 - d)


def agrupar_paradas(paradas: pd.DataFrame) -> pd.DataFrame:
    coords = np.radians(paradas[["lat", "lon"]].to_numpy())
    db = DBSCAN(eps=L.dbscan_raio_m / RAIO_TERRA_M, min_samples=L.dbscan_min_amostras,
                metric="haversine", algorithm="ball_tree").fit(coords)
    out = paradas.copy()
    out["local_cluster"] = db.labels_
    out["local_habitual"] = db.labels_ >= 0
    return out


def viagens_anomalas(viagens: pd.DataFrame, paradas: pd.DataFrame,
                     contaminacao: float = 0.02, seed: int = 0) -> pd.DataFrame:
    v = viagens.copy()
    # horário típico de cada motorista (média circular da hora de início)
    ang = 2 * np.pi * v["hora_inicio"] / 24
    tip = v.assign(s=np.sin(ang), c=np.cos(ang)).groupby("motorista_id")[["s", "c"]].mean()
    h_tip = (np.degrees(np.arctan2(tip["s"], tip["c"])) / 15) % 24
    v["desvio_horario_h"] = _desvio_circular(v["hora_inicio"], v["motorista_id"].map(h_tip))
    # raridade do horário: % das viagens do próprio motorista que começam a mais de 1,5 h desta
    def _raridade(horas):
        h = horas.to_numpy()
        return 100 * (_desvio_circular(h[:, None], h[None, :]) > 1.5).mean(axis=1)
    v["raridade_horario"] = v.groupby("motorista_id")["hora_inicio"].transform(_raridade)
    v["pct_km_noturno"] = 100 * v["km_noturno"] / v["km"].replace(0, np.nan)

    # a viagem termina num local habitual? (parada mais próxima do fim, até 150 m)
    hab = paradas[paradas["local_habitual"]]
    from sklearn.neighbors import BallTree
    v["fim_em_local_raro"] = 1                      # sem nenhum local habitual, todo fim é raro
    if len(hab):
        arvore = BallTree(np.radians(hab[["lat", "lon"]].to_numpy()), metric="haversine")
        dist, _ = arvore.query(np.radians(v[["lat_fim", "lon_fim"]].to_numpy()), k=1)
        v["fim_em_local_raro"] = (dist[:, 0] * RAIO_TERRA_M > 150).astype(int)

    X = v[ATRIBUTOS].fillna(0).to_numpy()
    X = RobustScaler().fit_transform(X)
    modelo = IsolationForest(n_estimators=300, contamination=contaminacao, random_state=seed).fit(X)
    v["score_anomalia"] = -modelo.score_samples(X)      # maior = mais estranho
    v["anomala"] = modelo.predict(X) == -1
    # explicação simples: atributo com maior desvio robusto em relação à frota
    z = pd.DataFrame(np.abs(X), columns=ATRIBUTOS, index=v.index)
    v["principal_motivo"] = z.idxmax(axis=1)
    return v
