"""
Zonas de risco em hexágonos H3.

Para cada hexágono (resolução 9, ~0,1 km²):
  exposição = km rodados dentro dele; eventos = frenagens + arrancadas bruscas.
  taxa bruta = eventos por 100 km.
Problema: hexágono com 2 km e 1 evento tem taxa altíssima por acaso.
Solução: estimador bayesiano empírico (Poisson-Gama), o mesmo raciocínio da
"credibilidade" dos atuários de seguros: a taxa de cada hexágono é puxada para a média
da área na proporção inversa da exposição.
    taxa_eb = (eventos + k * taxa_global) / (km + k)
k = 20 km é fixado à mão (por máxima verossimilhança daria menos, ou seja, menos encolhimento).
"Alto" é relativo: os 5% de maior taxa entre os hexágonos publicados da própria área.
Só publicamos hexágonos com exposição mínima e pelo menos 3 veículos distintos (LGPD).
"""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd

from .config import LIMIARES as L

TIPOS_RISCO = ("freada_brusca", "arrancada_brusca")


def celula(lat, lon, res=L.h3_res):
    return [h3.latlng_to_cell(a, b, res) for a, b in zip(lat, lon)]


def zonas_de_risco(p: pd.DataFrame, ev: pd.DataFrame, res: int = L.h3_res,
                   k_km: float = 20.0) -> pd.DataFrame:
    p = p.assign(h3=celula(p["lat_suave"], p["lon_suave"], res))
    expo = p.groupby("h3").agg(km=("dist_m", lambda s: s.sum() / 1000),
                               veiculos=("veiculo_id", "nunique"),
                               vel_media_kmh=("velocidade_kmh", "mean"),
                               pct_excesso=("em_excesso", "mean"))
    e = ev[ev["tipo"].isin(TIPOS_RISCO)]
    e = e.assign(h3=celula(e["lat"], e["lon"], res))
    cont = e.groupby("h3").size().rename("eventos")
    z = expo.join(cont, how="left").fillna({"eventos": 0})
    taxa_global = z["eventos"].sum() / z["km"].sum()
    z["taxa_bruta_100km"] = 100 * z["eventos"] / z["km"].replace(0, np.nan)
    z["taxa_eb_100km"] = 100 * (z["eventos"] + k_km * taxa_global) / (z["km"] + k_km)
    z["risco_relativo"] = z["taxa_eb_100km"] / (100 * taxa_global) if taxa_global > 0 else 1.0
    z["publicavel"] = (z["km"] >= L.h3_min_exposicao_km) & (z["veiculos"] >= L.h3_min_veiculos)
    pub = z["publicavel"]
    q95, q80 = z.loc[pub, "taxa_eb_100km"].quantile([0.95, 0.80])
    z["nivel"] = np.select([~pub, z["taxa_eb_100km"] >= q95, z["taxa_eb_100km"] >= q80],
                           ["sem_dados_suficientes", "alto", "medio"], "baixo")
    if not taxa_global > 0:                         # nenhum evento na área: não há hexágono de risco
        z.loc[pub, "nivel"] = "baixo"
    centro = [h3.cell_to_latlng(c) for c in z.index]
    z["lat"] = [c[0] for c in centro]
    z["lon"] = [c[1] for c in centro]
    z["pct_excesso"] = 100 * z["pct_excesso"]
    return z.reset_index().sort_values("taxa_eb_100km", ascending=False).reset_index(drop=True)


def km_em_zona_de_risco(p: pd.DataFrame, zonas: pd.DataFrame, res: int = L.h3_res) -> pd.Series:
    """km de cada motorista dentro de hexágonos de risco alto ou médio (indicador de exposição)."""
    risco = set(zonas.loc[zonas["nivel"].isin(["alto", "medio"]), "h3"])
    cel = celula(p["lat_suave"], p["lon_suave"], res)
    dentro = np.array([c in risco for c in cel])
    return (p["dist_m"].where(dentro, 0).groupby(p["motorista_id"]).sum() / 1000).rename("km_zona_risco")
