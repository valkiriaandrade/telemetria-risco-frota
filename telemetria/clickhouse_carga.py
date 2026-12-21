"""
Carga das camadas silver/gold no ClickHouse e consultas analíticas.

Dois modos, mesmo SQL (clickhouse/schema.sql e clickhouse/consultas.sql):
  * chdb (padrão): ClickHouse embarcado no processo Python, sem servidor. Serve para testar o
    esquema e as consultas no CI e no notebook.
  * servidor: `python -m telemetria.clickhouse_carga --host localhost` com o container do
    docker-compose, usando clickhouse-connect (HTTP, porta 8123).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from .config import GOLD, RAIZ, SILVER

DIR_SQL = RAIZ / "clickhouse"
COLS_PONTOS = ("veiculo_id, motorista_id, ts, lat_suave AS lat, lon_suave AS lon, velocidade_kmh, "
               "direcao, hdop, ignicao, viagem_id")
COLS_EVENTOS = "tipo, viagem_id, veiculo_id, motorista_id, ts, lat, lon, velocidade_kmh, limite_kmh, acel_ms2"


def _comandos(arquivo: Path) -> list[str]:
    sql = re.sub(r"--[^\n]*", "", arquivo.read_text(encoding="utf-8"))
    return [c.strip() for c in sql.split(";") if c.strip()]


def consultas_nomeadas(arquivo: Path = DIR_SQL / "consultas.sql") -> dict[str, str]:
    blocos = re.split(r"^-- name: (\w+)\s*$", arquivo.read_text(encoding="utf-8"), flags=re.M)
    out = {}
    for nome, corpo in zip(blocos[1::2], blocos[2::2]):
        out[nome] = re.sub(r"--[^\n]*", "", corpo).strip().rstrip(";")
    return out


def rodar_chdb(pasta_sessao: str | None = None, silver: Path = SILVER, gold: Path = GOLD) -> dict[str, pd.DataFrame]:
    """Cria o esquema, carrega os Parquets e roda todas as consultas. Retorna {nome: DataFrame}."""
    from chdb import session as chs
    s = chs.Session(pasta_sessao) if pasta_sessao else chs.Session()
    try:
        for c in _comandos(DIR_SQL / "schema.sql"):
            s.query(c)
        s.query("TRUNCATE TABLE IF EXISTS telemetria.pontos")
        s.query("TRUNCATE TABLE IF EXISTS telemetria.h3_diario")
        s.query("TRUNCATE TABLE IF EXISTS telemetria.eventos")
        s.query(f"INSERT INTO telemetria.pontos SELECT {COLS_PONTOS} "
                f"FROM file('{(silver / 'pontos.parquet').resolve().as_posix()}', Parquet)")
        s.query(f"INSERT INTO telemetria.eventos SELECT {COLS_EVENTOS} "
                f"FROM file('{(gold / 'eventos.parquet').resolve().as_posix()}', Parquet)")
        out = {}
        for nome, sql in consultas_nomeadas().items():
            out[nome] = s.query(sql, "DataFrame")
        out["_linhas"] = s.query("SELECT 'pontos' AS tabela, count() AS linhas FROM telemetria.pontos "
                                 "UNION ALL SELECT 'eventos', count() FROM telemetria.eventos "
                                 "UNION ALL SELECT 'h3_diario', count() FROM telemetria.h3_diario", "DataFrame")
        return out
    finally:
        s.close()


def carregar_servidor(host="localhost", porta=8123, usuario="default", senha="",
                      silver: Path = SILVER, gold: Path = GOLD) -> None:
    """Mesmo fluxo contra um ClickHouse de verdade (docker-compose up clickhouse)."""
    import clickhouse_connect
    cli = clickhouse_connect.get_client(host=host, port=porta, username=usuario, password=senha)
    for c in _comandos(DIR_SQL / "schema.sql"):
        cli.command(c)
    p = pd.read_parquet(silver / "pontos.parquet")
    p = p.rename(columns={"lat": "lat_bruta", "lon": "lon_bruta", "lat_suave": "lat", "lon_suave": "lon"})
    cli.insert_df("telemetria.pontos", p[["veiculo_id", "motorista_id", "ts", "lat", "lon", "velocidade_kmh",
                                          "direcao", "hdop", "ignicao", "viagem_id"]])
    e = pd.read_parquet(gold / "eventos.parquet")
    cli.insert_df("telemetria.eventos", e[[c.strip() for c in COLS_EVENTOS.split(",")]])
    for nome, sql in consultas_nomeadas().items():
        print(f"\n== {nome}\n", cli.query_df(sql).head(10).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", help="servidor ClickHouse; sem isso, usa o chdb embarcado")
    ap.add_argument("--porta", type=int, default=8123)
    a = ap.parse_args()
    if a.host:
        carregar_servidor(a.host, a.porta)
    else:
        for nome, df in rodar_chdb().items():
            print(f"\n== {nome}\n", df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
