"""
Limpeza (bronze -> silver): filtros de ruído de GPS.

Ordem das regras (cada ponto recebe o PRIMEIRO motivo de descarte):
  1. duplicado       mesmo veículo e mesmo instante
  2. fora_da_area    (0,0) ou fora da caixa de operação (bbox)
  3. hdop_alto       geometria de satélites ruim (HDOP > 5)
  4. salto           velocidade implícita até o ponto anterior E até o próximo > 180 km/h
                     (um ponto isolado longe dos vizinhos = multipercurso / "teletransporte")
Depois, suavização por veículo:
  * lat/lon_mediana: mediana móvel (janela 3), a referência simples;
  * lat/lon_suave:   filtro de Kalman + suavizador RTS (ver kalman.py), que usa a inércia do
                     veículo e o HDOP de cada ponto. É a posição usada no resto do pipeline.
                     No gabarito, o erro (RMSE) cai de 5,2 m (bruto) para 3,9 m (mediana)
                     e 2,7 m (Kalman + RTS).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LIMIARES as L
from .geo import haversine_m, segundos_epoca
from .kalman import kalman_trajetorias


def _velocidade_implicita(lat, lon, t):
    """Velocidade (km/h) do ponto anterior até este e deste até o próximo."""
    d = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    dt = np.diff(t).astype(float)
    v = np.where(dt > 0, d / np.maximum(dt, 1e-9) * 3.6, np.inf)
    v_ant = np.concatenate([[0.0], v])
    v_prox = np.concatenate([v, [0.0]])
    return v_ant, v_prox


def marcar_saltos(df_veic: pd.DataFrame, vmax_kmh: float = L.vel_implicita_max_kmh,
                  max_iter: int = 3) -> np.ndarray:
    """Marca saltos iterativamente (um salto grande pode 'esconder' outro ao lado)."""
    lat = df_veic["lat"].to_numpy()
    lon = df_veic["lon"].to_numpy()
    t = df_veic["t"].to_numpy()
    salto = np.zeros(len(df_veic), bool)
    for _ in range(max_iter):
        idx = np.flatnonzero(~salto)
        if len(idx) < 3:
            break
        v_ant, v_prox = _velocidade_implicita(lat[idx], lon[idx], t[idx])
        novo = (v_ant > vmax_kmh) & (v_prox > vmax_kmh)
        if not novo.any():
            break
        salto[idx[novo]] = True
    return salto


def limpar(bronze: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Retorna (silver, relatorio_qualidade, pontos_descartados)."""
    df = bronze.sort_values(["veiculo_id", "ts"]).reset_index(drop=True)
    df["t"] = segundos_epoca(df["ts"])
    motivo = pd.Series("", index=df.index, dtype=object)

    dup = df.duplicated(["veiculo_id", "ts"], keep="first")
    motivo[dup] = "duplicado"

    lat_min, lon_min, lat_max, lon_max = L.bbox
    fora = ~(df["lat"].between(lat_min, lat_max) & df["lon"].between(lon_min, lon_max))
    motivo[(motivo == "") & fora] = "fora_da_area"
    motivo[(motivo == "") & (df["hdop"] > L.hdop_max)] = "hdop_alto"

    for _, idx in df[motivo == ""].groupby("veiculo_id").groups.items():
        sub = df.loc[idx]
        s = marcar_saltos(sub)
        motivo[np.asarray(idx)[s]] = "salto"

    df["motivo_descarte"] = motivo.replace("", None)
    relatorio = (df["motivo_descarte"].fillna("mantido").value_counts()
                 .rename_axis("regra").reset_index(name="pontos"))
    relatorio["pct"] = (100 * relatorio["pontos"] / len(df)).round(3)

    descartados = df.loc[df["motivo_descarte"].notna(), ["veiculo_id", "ts", "lat", "lon", "hdop",
                                                          "motivo_descarte"]]
    silver = df[df["motivo_descarte"].isna()].drop(columns="motivo_descarte").copy()
    # filtro de mediana móvel por veículo (tira o tremido sem arredondar curvas como a média)
    g = silver.groupby("veiculo_id", group_keys=False)
    for c in ["lat", "lon"]:
        silver[f"{c}_mediana"] = g[c].transform(
            lambda s: s.rolling(L.janela_mediana, center=True, min_periods=1).median())
    silver = silver.reset_index(drop=True)
    silver["lat_suave"], silver["lon_suave"] = kalman_trajetorias(silver)
    return silver.reset_index(drop=True), relatorio, descartados.reset_index(drop=True)
