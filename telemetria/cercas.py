"""
Cercas eletrônicas (geofences) com GeoPandas + Shapely, e exportação geoespacial.

1) Cerca da BASE de cada veículo, aprendida dos dados (não digitada à mão):
   as paradas já agrupadas pelo DBSCAN (anomalias.agrupar_paradas) dizem onde cada veículo
   passa mais tempo parado. O local com mais horas de parada é a base. A cerca é o
   polígono convexo dessas paradas com um buffer de 150 m (em metros, no SIRGAS 2000 / UTM 23S).
2) Alerta "saida_da_base_madrugada": o veículo estava estacionado na base (10 min ou mais dentro
   da cerca) e cruza a cerca de dentro para fora entre 0h e 5h.
   O teste ponto-no-polígono é um spatial join (geopandas.sjoin). Pega roubo a partir do pátio
   e uso indevido do veículo de madrugada, e é uma regra que a central entende na hora.
3) Exportação: cercas, zonas de risco H3 e pontos críticos num GeoPackage (abre no QGIS) e em
   GeoJSON, para quem consome em mapa web.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import FUSO_LOCAL

CRS_METRICO = "EPSG:31983"
BUFFER_BASE_M = 150.0
HORA_INI, HORA_FIM = 0, 5
MIN_NA_BASE_S = 600


def cercas_de_base(paradas: pd.DataFrame):
    """Uma cerca (polígono) por veículo, em volta do local onde ele mais fica parado."""
    import geopandas as gpd

    p = paradas[paradas["local_cluster"] >= 0]
    horas = p.groupby(["veiculo_id", "local_cluster"])["duracao_min"].sum().reset_index()
    base = horas.sort_values("duracao_min", ascending=False).drop_duplicates("veiculo_id")
    p = p.merge(base[["veiculo_id", "local_cluster"]], on=["veiculo_id", "local_cluster"])
    g = gpd.GeoDataFrame(p, geometry=gpd.points_from_xy(p["lon"], p["lat"]), crs="EPSG:4326").to_crs(CRS_METRICO)
    cercas = g.dissolve(by="veiculo_id", aggfunc={"local_cluster": "first", "duracao_min": "sum"})
    cercas["geometry"] = cercas.geometry.convex_hull.buffer(BUFFER_BASE_M)
    cercas = cercas.rename(columns={"duracao_min": "horas_paradas"}).reset_index()
    cercas["horas_paradas"] = (cercas["horas_paradas"] / 60).round(1)
    cercas["area_ha"] = (cercas.geometry.area / 1e4).round(1)
    return cercas[["veiculo_id", "local_cluster", "horas_paradas", "area_ha", "geometry"]]


def alertas_de_cerca(pontos: pd.DataFrame, cercas) -> pd.DataFrame:
    """Saídas da cerca da base entre 0h e 5h (hora local)."""
    import geopandas as gpd

    p = pontos.sort_values(["veiculo_id", "t"]).reset_index(drop=True)
    g = gpd.GeoDataFrame(p[["veiculo_id", "t", "ts"]],
                         geometry=gpd.points_from_xy(p["lon_suave"], p["lat_suave"]), crs="EPSG:4326").to_crs(CRS_METRICO)
    dentro = gpd.sjoin(g, cercas[["veiculo_id", "geometry"]], how="left", predicate="within")
    # o join é com a cerca DO PRÓPRIO veículo
    dentro = dentro[(dentro["veiculo_id_left"] == dentro["veiculo_id_right"]) | dentro["veiculo_id_right"].isna()]
    na_base = np.zeros(len(p), bool)
    na_base[dentro.index[dentro["veiculo_id_right"].notna()].unique()] = True
    mesmo = np.r_[False, p["veiculo_id"].to_numpy()[1:] == p["veiculo_id"].to_numpy()[:-1]]
    # um ou dois pontos fora entre pontos dentro é salto de GPS, não saída
    fora = ~na_base
    for k in (1, 2):
        volta = np.r_[na_base[k:], np.zeros(k, bool)] & np.r_[mesmo[k:], np.zeros(k, bool)]
        antes = np.r_[False, na_base[:-1]] & mesmo
        if k == 1:
            na_base = na_base | (fora & antes & volta)
        else:
            seguinte_fora = np.r_[~na_base[1:], False] & np.r_[mesmo[1:], False]
            dois = fora & antes & seguinte_fora & volta
            na_base = na_base | dois | np.r_[False, dois[:-1]]
    saiu = mesmo & np.r_[False, na_base[:-1]] & ~na_base
    # só conta a saída de quem estava estacionado na base (>= MIN_NA_BASE_S dentro da cerca);
    # passar de carro pela cerca durante uma entrega noturna não é "saída da base"
    t = p["t"].to_numpy()
    inicio_dentro = na_base & ~(mesmo & np.r_[False, na_base[:-1]])
    t_entrou = pd.Series(np.where(inicio_dentro, t, np.nan)).ffill().to_numpy()
    saiu &= np.r_[False, (t - t_entrou)[:-1] >= MIN_NA_BASE_S]
    hora = p["ts"].dt.tz_convert(FUSO_LOCAL).dt.hour
    flag = saiu & (hora >= HORA_INI).to_numpy() & (hora < HORA_FIM).to_numpy()
    out = p.loc[flag, ["veiculo_id", "ts", "lat_suave", "lon_suave"]].rename(
        columns={"ts": "ts_alerta", "lat_suave": "lat", "lon_suave": "lon"})
    out["tipo"] = "saida_da_base_madrugada"
    out["prioridade"] = "alta"
    return out.reset_index(drop=True)


def exportar(destino_dir: Path, cercas=None, zonas: pd.DataFrame | None = None,
             pontos_criticos: pd.DataFrame | None = None) -> Path:
    """Grava camadas num GeoPackage (QGIS) e as zonas de risco também em GeoJSON (web)."""
    import geopandas as gpd
    import h3
    from shapely.geometry import Polygon

    destino_dir.mkdir(parents=True, exist_ok=True)
    gpkg = destino_dir / "telemetria.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    if cercas is not None and len(cercas):
        cercas.to_crs("EPSG:4326").to_file(gpkg, layer="cercas_base", driver="GPKG")
    if zonas is not None and len(zonas):
        z = zonas[zonas["publicavel"]].copy()
        geoms = [Polygon([(lon, lat) for lat, lon in h3.cell_to_boundary(c)]) for c in z["h3"]]
        zg = gpd.GeoDataFrame(z.drop(columns=[c for c in ["lat", "lon"] if c in z]), geometry=geoms, crs="EPSG:4326")
        zg.to_file(gpkg, layer="zonas_risco_h3", driver="GPKG")
        zg.to_file(destino_dir / "zonas_risco_h3.geojson", driver="GeoJSON")
    if pontos_criticos is not None and len(pontos_criticos):
        pc = gpd.GeoDataFrame(pontos_criticos, geometry=gpd.points_from_xy(pontos_criticos["lon"], pontos_criticos["lat"]),
                              crs="EPSG:4326")
        pc.to_file(gpkg, layer="pontos_criticos", driver="GPKG")
    return gpkg
