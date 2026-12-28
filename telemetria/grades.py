"""
H3 x S2 x Geohash: três jeitos de indexar o espaço em células, comparados nos mesmos eventos.

  * H3 (Uber):      hexágonos. Os 6 vizinhos ficam à mesma distância do centro, o que é bom
                    para suavizar e para "vizinhança de risco". Área quase constante.
  * S2 (Google):    quadrados curvos projetados de um cubo. Hierarquia exata (cada célula tem
                    4 filhas), ótimo para cobrir polígonos e para índices em bancos (Bigtable,
                    BigQuery GEOGRAPHY). 8 vizinhos a distâncias diferentes (lado x diagonal).
  * Geohash:        retângulos de lat/lon codificados em base32. Prefixo comum = perto (dá para
                    indexar com um B-tree comum, LIKE 'abc%'), mas a célula muda de forma com a
                    latitude e vizinhos podem ter prefixos totalmente diferentes (bordas).
Comparamos, na resolução mais parecida com a H3 res 9 (~0,1 km²): número de células, área média,
variação da área e se há uma célula do top 10 de freadas com o CENTRO a até 300 m do ponto crítico
(hotspot) verdadeiro. Esse critério penaliza células grandes, cujo centro pode ficar longe do ponto.
"""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd
import pygeohash as pgh
import s2sphere

from .geo import RAIO_TERRA_M, haversine_m





def _s2_celula(lat, lon, nivel):
    return s2sphere.CellId.from_lat_lng(s2sphere.LatLng.from_degrees(lat, lon)).parent(nivel)


def _s2_area_km2(cid):
    return s2sphere.Cell(cid).exact_area() * (RAIO_TERRA_M / 1000) ** 2


def _s2_centro(cid):
    ll = cid.to_lat_lng()
    return ll.lat().degrees, ll.lng().degrees


def _geohash_area_km2(gh):
    lat, lon, dlat, dlon = pgh.decode_exactly(gh)
    altura = 2 * dlat * np.pi / 180 * RAIO_TERRA_M / 1000
    largura = 2 * dlon * np.pi / 180 * RAIO_TERRA_M / 1000 * np.cos(np.radians(lat))
    return altura * largura


def indexar(ev: pd.DataFrame, h3_res=9, s2_nivel=15, gh_prec=6) -> pd.DataFrame:
    out = ev[["lat", "lon"]].copy()
    out["h3"] = [h3.latlng_to_cell(a, b, h3_res) for a, b in zip(ev["lat"], ev["lon"])]
    out["s2"] = [_s2_celula(a, b, s2_nivel).to_token() for a, b in zip(ev["lat"], ev["lon"])]
    out["geohash"] = [pgh.encode(a, b, precision=gh_prec) for a, b in zip(ev["lat"], ev["lon"])]
    return out


def comparar(ev: pd.DataFrame, hotspots: pd.DataFrame | None = None,
             config=(("h3", 9), ("s2", 15), ("geohash", 6), ("h3", 10), ("s2", 16), ("geohash", 7))) -> pd.DataFrame:
    """Uma linha por (grade, resolução), com métricas que importam para zonas de risco."""
    fre = ev[ev["tipo"] == "freada_brusca"]
    linhas = []
    for grade, res in config:
        if grade == "h3":
            cel = [h3.latlng_to_cell(a, b, res) for a, b in zip(fre["lat"], fre["lon"])]
            area = lambda c: h3.cell_area(c, unit="km^2")                       # noqa: E731
            centro = h3.cell_to_latlng
            vizinhos, dist_viz = 6, "iguais"
        elif grade == "s2":
            cel = [_s2_celula(a, b, res).to_token() for a, b in zip(fre["lat"], fre["lon"])]
            area = lambda c: _s2_area_km2(s2sphere.CellId.from_token(c))       # noqa: E731
            centro = lambda c: _s2_centro(s2sphere.CellId.from_token(c))       # noqa: E731
            vizinhos, dist_viz = 8, "lado ≠ diagonal"
        else:
            cel = [pgh.encode(a, b, precision=res) for a, b in zip(fre["lat"], fre["lon"])]
            area = _geohash_area_km2
            centro = lambda c: pgh.decode(c)                                    # noqa: E731
            vizinhos, dist_viz = 8, "lado ≠ diagonal"
        cont = pd.Series(cel).value_counts()
        areas = np.array([area(c) for c in cont.index])
        lin = {"grade": grade, "resolucao": res, "celulas_com_freada": len(cont),
               "area_media_km2": round(float(areas.mean()), 4),
               "variacao_area_pct": round(100 * float(areas.std() / areas.mean()), 2),
               "vizinhos": vizinhos, "distancia_aos_vizinhos": dist_viz,
               "freadas_na_celula_top": int(cont.iloc[0])}
        if hotspots is not None and len(hotspots):
            topo = [centro(c) for c in cont.index[:10]]
            achados = 0
            for _, hs in hotspots.iterrows():
                d = [haversine_m(hs["lat"], hs["lon"], a, b) for a, b in topo]
                achados += int(min(d) <= 300)
            lin["hotspots_no_top10"] = achados
        linhas.append(lin)
    return pd.DataFrame(linhas)
