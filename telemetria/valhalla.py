"""
Cliente do Valhalla (/trace_attributes), o segundo motor de map matching sobre o grafo do OpenStreetMap.

O Valhalla é um motor de rotas open source (C++), como o OSRM, e também faz map matching por HMM.
A diferença que importa aqui:
- o OSRM (osrm.py) é mais rápido e devolve a posição casada e o nome da via;
- o Valhalla devolve, para cada trecho casado, os atributos da via, inclusive o limite de velocidade
  (`speed_limit`) e a classe (`road_class`), que é o que o score de excesso de velocidade usa.

Quando o OSM não tem o limite (maxspeed) da via, o limite cai no padrão por classe de via
(osm.LIMITE_PADRAO), e a coluna `limite_origem` diz de onde veio cada valor.

O docker-compose sobe o Valhalla com o recorte do Sudeste (Geofabrik), no perfil "valhalla":
    docker compose --profile valhalla up valhalla
O ambiente de CI não baixa o OSM, então o cliente é testado com respostas gravadas
(tests/test_extras.py).

    from telemetria.valhalla import casar_trajeto
    casar_trajeto(pontos_da_viagem, url="http://localhost:8002")
"""
from __future__ import annotations

import httpx
import pandas as pd

from .osm import LIMITE_PADRAO

# Classes de via do Valhalla -> classes do osm.LIMITE_PADRAO
CLASSE_VALHALLA = {"motorway": "motorway", "trunk": "trunk", "primary": "primary",
                   "secondary": "secondary", "tertiary": "tertiary", "unclassified": "unclassified",
                   "residential": "residential", "service_other": "service"}

ATRIBUTOS = ["edge.names", "edge.speed_limit", "edge.road_class", "edge.way_id",
             "matched.point", "matched.type", "matched.edge_index", "matched.distance_from_trace_point"]


def _limite(aresta: dict) -> tuple[float | None, str | None]:
    """Limite em km/h da aresta: o do OSM quando existe; senão o padrão da classe de via."""
    lim = aresta.get("speed_limit")
    if isinstance(lim, (int, float)) and lim > 0:
        return float(lim), "valhalla"
    padrao = LIMITE_PADRAO.get(CLASSE_VALHALLA.get(aresta.get("road_class"), ""))
    return (float(padrao), "padrao_classe") if padrao is not None else (None, None)


def casar_trajeto(viagem: pd.DataFrame, url: str = "http://localhost:8002", raio_m: float = 15.0,
                  precisao_gps_m: float = 5.0, cliente: httpx.Client | None = None) -> pd.DataFrame:
    """Envia lat/lon/tempo de uma viagem para /trace_attributes e devolve uma linha por ponto de entrada."""
    pedido = {
        "shape": [{"lat": float(la), "lon": float(lo), "time": int(t)}
                  for la, lo, t in zip(viagem["lat"], viagem["lon"], viagem["t"])],
        "costing": "auto",
        "shape_match": "map_snap",
        "use_timestamps": True,
        "trace_options": {"search_radius": raio_m, "gps_accuracy": precisao_gps_m},
        "filters": {"attributes": ATRIBUTOS, "action": "include"},
    }
    c = cliente or httpx.Client(base_url=url, timeout=60)
    r = c.post("/trace_attributes", json=pedido)
    try:
        corpo = r.json()
    except ValueError:
        corpo = {}
    if isinstance(corpo, dict) and ("error_code" in corpo or "error" in corpo):
        raise RuntimeError(f"Valhalla: {corpo.get('error_code', '')} {corpo.get('error', '')}".strip())
    r.raise_for_status()

    arestas = corpo.get("edges", [])
    linhas = []
    for i, mp in enumerate(corpo.get("matched_points", [])):
        tipo = mp.get("type")
        if tipo == "unmatched":            # ponto que o Valhalla não conseguiu pôr em nenhuma via
            linhas.append({"i": i, "casado": False, "tipo": tipo})
            continue
        k = mp.get("edge_index")
        aresta = arestas[k] if k is not None and 0 <= k < len(arestas) else {}
        limite, origem = _limite(aresta)
        nomes = aresta.get("names") or [None]
        linhas.append({"i": i, "casado": True, "tipo": tipo, "lat_via": mp.get("lat"), "lon_via": mp.get("lon"),
                       "distancia_m": mp.get("distance_from_trace_point"), "via": nomes[0],
                       "way_id": aresta.get("way_id"), "classe_via": aresta.get("road_class"),
                       "limite_kmh": limite, "limite_origem": origem})
    colunas = ["i", "casado", "tipo", "lat_via", "lon_via", "distancia_m", "via", "way_id",
               "classe_via", "limite_kmh", "limite_origem"]
    return pd.DataFrame(linhas, columns=colunas)
