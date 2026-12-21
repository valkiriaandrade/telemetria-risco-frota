"""
API do rastreador SIMULADA (o "fornecedor"), para exercitar a extração como ela é na vida real:
autenticação por token, paginação, limite de requisições (HTTP 429 com Retry-After) e falhas
intermitentes (HTTP 503). Os dados vêm de data/fonte_rastreador/, gravada pelo simulador.

    uvicorn telemetria.fonte_api:app --port 9000
    GET /v1/dias                                   dias disponíveis
    GET /v1/posicoes?data=2026-11-03&pagina=1      posições do dia (UTC), paginadas
"""
from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse

from .config import DADOS

PASTA_FONTE = Path(os.environ.get("TELEMETRIA_FONTE", DADOS / "fonte_rastreador"))
TOKEN = os.environ.get("TELEMETRIA_API_TOKEN", "token-de-desenvolvimento")
TAMANHO_PAGINA = 5000

app = FastAPI(title="API do rastreador (simulada)", version="1.0")
_falhas = {"pct_503": float(os.environ.get("FALHA_503_PCT", "0")),
           "pct_429": float(os.environ.get("FALHA_429_PCT", "0"))}


def configurar_falhas(pct_503: float = 0.0, pct_429: float = 0.0, seed: int | None = None):
    _falhas.update(pct_503=pct_503, pct_429=pct_429)
    if seed is not None:
        random.seed(seed)


def _autenticar(authorization: str | None = Header(default=None)):
    if authorization != f"Bearer {TOKEN}":
        raise HTTPException(401, "token inválido")


@lru_cache(maxsize=64)
def _dia(data: str) -> pd.DataFrame:
    arq = PASTA_FONTE / f"telemetria_{data}.csv.gz"
    if not arq.exists():
        raise HTTPException(404, f"sem dados para {data}")
    return pd.read_csv(arq, dtype=str)


@app.get("/v1/dias", dependencies=[Depends(_autenticar)])
def dias():
    return sorted(a.name[11:21] for a in PASTA_FONTE.glob("telemetria_*.csv.gz"))


@app.get("/v1/posicoes", dependencies=[Depends(_autenticar)])
def posicoes(data: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$"), pagina: int = Query(1, ge=1),
             tamanho: int = Query(TAMANHO_PAGINA, ge=100, le=20000)):
    sorteio = random.random()
    if sorteio < _falhas["pct_429"]:
        return JSONResponse({"erro": "limite de requisições"}, status_code=429, headers={"Retry-After": "1"})
    if sorteio < _falhas["pct_429"] + _falhas["pct_503"]:
        return JSONResponse({"erro": "indisponível"}, status_code=503)
    df = _dia(data)
    total = max(1, -(-len(df) // tamanho))
    parte = df.iloc[(pagina - 1) * tamanho: pagina * tamanho]
    return {"data": data, "pagina": pagina, "total_paginas": total, "total_registros": len(df),
            "posicoes": parte.where(parte.notna(), None).to_dict(orient="records")}
