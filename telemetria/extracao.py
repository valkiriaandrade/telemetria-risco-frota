"""
Extração da API do rastreador -> camada raw (E do ETL).

  * paginação até a última página do dia;
  * retry com backoff exponencial + jitter em 429/5xx e erros de rede, respeitando Retry-After;
  * escrita atômica (arquivo temporário + rename): um arquivo raw nunca fica pela metade;
  * marca d'água (watermark) em data/estado/extracao.json: dias já completos não são baixados
    de novo; o último dia é sempre rebaixado, porque pode ter chegado dado atrasado.

    python -m telemetria.extracao --url http://localhost:9000
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from pathlib import Path

import httpx
import pandas as pd

from .config import DADOS, RAW

log = logging.getLogger(__name__)
ESTADO = DADOS / "estado" / "extracao.json"
REPETIVEIS = {429, 500, 502, 503, 504}


class ErroDeExtracao(RuntimeError):
    pass


def _get(cliente: httpx.Client, url: str, params=None, tentativas=6, base_s=0.5, dormir=time.sleep):
    for k in range(tentativas):
        try:
            r = cliente.get(url, params=params)
        except (httpx.TransportError, httpx.TimeoutException) as e:
            erro, espera = str(e), base_s * 2 ** k
        else:
            if r.status_code < 400:
                return r.json()
            if r.status_code not in REPETIVEIS:
                raise ErroDeExtracao(f"{url} {params}: HTTP {r.status_code} {r.text[:200]}")
            erro = f"HTTP {r.status_code}"
            try:
                espera = float(r.headers.get("Retry-After", ""))
            except ValueError:                                   # sem cabeçalho, ou em formato de data
                espera = base_s * 2 ** k
        espera *= 1 + random.random() * 0.25                     # jitter: não sincroniza os retries
        log.warning("tentativa %d falhou (%s), nova tentativa em %.1f s", k + 1, erro, espera)
        _get.retries += 1
        dormir(espera)
    raise ErroDeExtracao(f"{url} {params}: desisti após {tentativas} tentativas")


_get.retries = 0


def extrair(cliente: httpx.Client, destino: Path = RAW, estado_arq: Path = ESTADO,
            dias: list[str] | None = None, dormir=time.sleep) -> dict:
    estado = json.loads(estado_arq.read_text()) if estado_arq.exists() else {"dias_completos": []}
    disponiveis = dias or _get(cliente, "/v1/dias", dormir=dormir)
    ultimo = max(disponiveis)
    pendentes = [d for d in disponiveis if d not in estado["dias_completos"] or d == ultimo]
    destino.mkdir(parents=True, exist_ok=True)
    _get.retries = 0
    linhas = 0
    for dia in pendentes:
        pagina, total, partes = 1, 1, []
        while pagina <= total:
            r = _get(cliente, "/v1/posicoes", {"data": dia, "pagina": pagina}, dormir=dormir)
            partes.append(pd.DataFrame(r["posicoes"]))
            total = r["total_paginas"]
            pagina += 1
        df = pd.concat(partes, ignore_index=True)
        final = destino / f"telemetria_{dia}.csv.gz"
        tmp = final.with_suffix(".tmp")
        df.to_csv(tmp, index=False, compression={"method": "gzip", "mtime": 1})   # mesmo dado, mesmo hash
        os.replace(tmp, final)                                   # rename atômico
        linhas += len(df)
        if dia != ultimo and dia not in estado["dias_completos"]:
            estado["dias_completos"].append(dia)
    estado["dias_completos"] = sorted(estado["dias_completos"])
    estado["watermark"] = max(estado["dias_completos"], default=None)
    estado_arq.parent.mkdir(parents=True, exist_ok=True)
    estado_arq.write_text(json.dumps(estado, indent=2))
    res = {"dias_baixados": pendentes, "linhas": linhas, "retries": _get.retries,
           "watermark": estado["watermark"]}
    log.info("Extração: %s", res)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("TELEMETRIA_API_URL", "http://localhost:9000"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    token = os.environ.get("TELEMETRIA_API_TOKEN", "token-de-desenvolvimento")
    with httpx.Client(base_url=a.url, headers={"Authorization": f"Bearer {token}"}, timeout=30) as c:
        print(extrair(c))


if __name__ == "__main__":
    main()
