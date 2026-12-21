"""
Cliente do OSRM (/match), o motor de rotas open source sobre o grafo do OpenStreetMap.

O OSRM faz o mesmo HMM + Viterbi do osm.map_matching_hmm, em C++ e com o grafo completo
(mão de direção, conversões proibidas). O docker-compose sobe um OSRM com o recorte do
estado de São Paulo (Geofabrik). Este ambiente de desenvolvimento não tem acesso ao
download do OSM, então o cliente é testado com respostas gravadas (tests/test_extras.py).

    from telemetria.osrm import casar_trajeto
    casar_trajeto(pontos_da_viagem, url="http://localhost:5000")
"""
from __future__ import annotations

import httpx
import pandas as pd


def casar_trajeto(viagem: pd.DataFrame, url: str = "http://localhost:5000", raio_m: float = 15.0,
                  cliente: httpx.Client | None = None) -> pd.DataFrame:
    """Envia lon/lat/timestamp de uma viagem para /match/v1/driving e devolve um ponto casado por linha."""
    coords = ";".join(f"{lo:.6f},{la:.6f}" for la, lo in zip(viagem["lat"], viagem["lon"]))
    ts = ";".join(str(int(t)) for t in viagem["t"])
    raios = ";".join([str(raio_m)] * len(viagem))
    params = {"timestamps": ts, "radiuses": raios, "annotations": "speed,distance",
              "overview": "false", "tidy": "true", "gaps": "split"}
    c = cliente or httpx.Client(base_url=url, timeout=30)
    r = c.get(f"/match/v1/driving/{coords}", params=params)
    r.raise_for_status()
    corpo = r.json()
    if corpo.get("code") != "Ok":
        raise RuntimeError(f"OSRM: {corpo.get('code')} {corpo.get('message', '')}")
    linhas = []
    for i, wp in enumerate(corpo["tracepoints"]):
        if wp is None:                     # ponto descartado pelo OSRM (fora da via / outlier)
            linhas.append({"i": i, "casado": False})
            continue
        lo, la = wp["location"]
        linhas.append({"i": i, "casado": True, "lat_via": la, "lon_via": lo, "via": wp.get("name"),
                       "distancia_m": wp.get("distance"), "trecho": wp.get("matchings_index")})
    return pd.DataFrame(linhas)
