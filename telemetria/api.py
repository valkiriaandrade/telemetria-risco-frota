"""
API de consulta (FastAPI) sobre a camada gold, lida direto do Parquet com DuckDB.

    uvicorn telemetria.api:app --reload      ->  http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import h3
from fastapi import FastAPI, HTTPException, Query

from .config import GOLD, LIMIARES

app = FastAPI(title="Telemetria e risco veicular",
              description="Score de risco, zonas de risco H3, viagens e alertas de segurança.",
              version="1.0.0")


def _gold(nome: str) -> str:
    caminho = Path(GOLD) / f"{nome}.parquet"
    if not caminho.exists():
        raise HTTPException(503, f"Camada gold sem '{nome}'. Rode: python -m telemetria.pipeline")
    return caminho.as_posix()


def _consulta(sql: str, params: list | None = None) -> list[dict]:
    con = duckdb.connect()
    try:
        df = con.execute(sql, params or []).df()
    finally:
        con.close()
    return json.loads(df.to_json(orient="records", date_format="iso"))


@app.get("/saude")
def saude():
    arquivos = sorted(p.name for p in Path(GOLD).glob("*.parquet"))
    return {"status": "ok" if arquivos else "sem_dados", "tabelas_gold": arquivos}


@app.get("/motoristas")
def ranking_motoristas(faixa: str | None = Query(None, pattern="^(baixo|moderado|alto)$")):
    sql = f"""SELECT motorista_id, score_risco, faixa, km, viagens, freadas_100km,
                     arrancadas_100km, pct_tempo_excesso, pct_km_noturno, pct_km_zona_risco,
                     confiabilidade
              FROM read_parquet('{_gold("score_motoristas")}')
              {"WHERE faixa = ?" if faixa else ""}
              ORDER BY score_risco DESC"""
    return _consulta(sql, [faixa] if faixa else [])


@app.get("/motoristas/{motorista_id}")
def motorista(motorista_id: str):
    r = _consulta(f"SELECT * FROM read_parquet('{_gold('score_motoristas')}') WHERE motorista_id = ?",
                  [motorista_id])
    if not r:
        raise HTTPException(404, "motorista não encontrado")
    viagens = _consulta(f"""SELECT viagem_id, inicio, km, duracao_min, n_freada_brusca,
                                   n_excesso_velocidade, anomala
                            FROM read_parquet('{_gold('viagens')}')
                            WHERE motorista_id = ? ORDER BY inicio DESC LIMIT 20""", [motorista_id])
    return {**r[0], "ultimas_viagens": viagens}


@app.get("/zonas-risco")
def zonas_risco(nivel: str = Query("alto", pattern="^(alto|medio|baixo)$"), limite: int = Query(50, ge=1, le=500)):
    """GeoJSON dos hexágonos H3 (pronto para abrir no QGIS, kepler.gl ou geojson.io)."""
    linhas = _consulta(f"""SELECT h3, km, eventos, taxa_eb_100km, risco_relativo, veiculos, nivel
                           FROM read_parquet('{_gold('zonas_h3')}')
                           WHERE nivel = ? ORDER BY taxa_eb_100km DESC LIMIT ?""", [nivel, limite])
    feats = []
    for z in linhas:
        anel = [[lon, lat] for lat, lon in h3.cell_to_boundary(z["h3"])]
        feats.append({"type": "Feature", "properties": z,
                      "geometry": {"type": "Polygon", "coordinates": [anel + [anel[0]]]}})
    return {"type": "FeatureCollection", "features": feats}


@app.get("/risco-local")
def risco_local(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)):
    """Qual o nível de risco do hexágono onde está este ponto? (ex.: para alertar o motorista)"""
    cel = h3.latlng_to_cell(lat, lon, LIMIARES.h3_res)
    r = _consulta(f"SELECT * FROM read_parquet('{_gold('zonas_h3')}') WHERE h3 = ? AND publicavel", [cel])
    return r[0] if r else {"h3": cel, "nivel": "sem_dados_suficientes"}


@app.get("/viagens/anomalas")
def viagens_anomalas(limite: int = Query(20, ge=1, le=200)):
    return _consulta(f"""SELECT viagem_id, motorista_id, inicio, km, vel_max_kmh, hora_inicio,
                                score_anomalia, principal_motivo
                         FROM read_parquet('{_gold('viagens')}')
                         WHERE anomala ORDER BY score_anomalia DESC LIMIT ?""", [limite])


@app.get("/seguranca/ocorrencias")
def ocorrencias(prioridade: str | None = Query(None, pattern="^(alta|media)$")):
    """Fila da central de monitoramento: ocorrências de possível roubo/furto."""
    sql = f"""SELECT * FROM read_parquet('{_gold('ocorrencias_seguranca')}')
              {"WHERE prioridade = ?" if prioridade else ""}
              ORDER BY prioridade, primeiro_alerta"""
    return _consulta(sql, [prioridade] if prioridade else [])
