"""Funções geodésicas vetorizadas (numpy)."""
import numpy as np

RAIO_TERRA_M = 6_371_008.8


def haversine_m(lat1, lon1, lat2, lon2):
    """Distância em metros sobre a esfera (fórmula de haversine). Aceita escalares ou arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * RAIO_TERRA_M * np.arcsin(np.sqrt(a))


def rumo_graus(lat1, lon1, lat2, lon2):
    """Rumo (bearing) inicial de 1 para 2, em graus de 0 a 360 (0 = norte)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def metros_para_latlon(x, y, lat0, lon0):
    """Plano local (x leste, y norte, em metros) para lat/lon. Bom para áreas de dezenas de km."""
    lat = lat0 + np.degrees(np.asarray(y) / RAIO_TERRA_M)
    lon = lon0 + np.degrees(np.asarray(x) / (RAIO_TERRA_M * np.cos(np.radians(lat0))))
    return lat, lon


def latlon_para_metros(lat, lon, lat0, lon0):
    y = np.radians(np.asarray(lat) - lat0) * RAIO_TERRA_M
    x = np.radians(np.asarray(lon) - lon0) * RAIO_TERRA_M * np.cos(np.radians(lat0))
    return x, y


def segundos_epoca(ts):
    """Timestamp (com fuso) -> segundos desde 1970, independente da resolução (ns, us, ms)."""
    import pandas as pd
    return ((ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()).round().astype("int64")
