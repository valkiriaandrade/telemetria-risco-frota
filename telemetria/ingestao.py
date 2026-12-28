"""
Ingestão: arquivos brutos da API do rastreador -> camada bronze em Parquet particionado.

Regras da bronze: tipos corretos, contrato de dados validado, identificadores
pseudonimizados, metadados de linhagem (arquivo de origem e hora da ingestão).
Linhas que quebram o contrato vão para quarentena em vez de derrubar o pipeline.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BRONZE, FUSO_LOCAL, RAW
from .lgpd import pseudonimizar

log = logging.getLogger(__name__)

CONTRATO = {
    "placa": "string", "motorista_id": "string", "ts": "string", "lat": "float64",
    "lon": "float64", "velocidade_kmh": "float64", "direcao": "float64", "hdop": "float64",
    "satelites": "int64", "ignicao": "int64",
}


def salvar_raw(df_raw: pd.DataFrame, pasta: Path = RAW) -> list[Path]:
    """Simula o pouso dos arquivos da API: um CSV comprimido por dia (UTC)."""
    pasta.mkdir(parents=True, exist_ok=True)
    dia = df_raw["ts"].str[:10]
    arquivos = []
    for d, parte in df_raw.groupby(dia):
        arq = pasta / f"telemetria_{d}.csv.gz"
        parte.to_csv(arq, index=False)
        arquivos.append(arq)
    return arquivos


def validar_contrato(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa linhas válidas de linhas em quarentena, com o motivo."""
    faltando = set(CONTRATO) - set(df.columns)
    if faltando:
        raise ValueError(f"Arquivo fora do contrato, colunas ausentes: {sorted(faltando)}")
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce", format="ISO8601")
    for c in ["lat", "lon", "velocidade_kmh", "direcao", "hdop", "satelites", "ignicao"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    motivo = pd.Series("", index=df.index)
    motivo[df["ts"].isna()] = "ts_invalido"
    motivo[(motivo == "") & df[["lat", "lon"]].isna().any(axis=1)] = "coordenada_nula"
    motivo[(motivo == "") & ~df["lat"].between(-90, 90)] = "lat_fora_do_intervalo"
    motivo[(motivo == "") & ~df["lon"].between(-180, 180)] = "lon_fora_do_intervalo"
    motivo[(motivo == "") & ~(df["velocidade_kmh"] >= 0)] = "velocidade_invalida"
    motivo[(motivo == "") & ~(df["hdop"] > 0)] = "hdop_invalido"
    motivo[(motivo == "") & df[["satelites", "ignicao"]].isna().any(axis=1)] = "sensor_nulo"
    motivo[(motivo == "") & (df["placa"].isna() | df["motorista_id"].isna())] = "sem_identificador"
    quarentena = df[motivo != ""].assign(motivo=motivo[motivo != ""])
    return df[motivo == ""], quarentena


def _hash(arq: Path) -> str:
    h = hashlib.sha256()
    with open(arq, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def _ler_estado(caminho: Path) -> dict:
    return json.loads(caminho.read_text(encoding="utf-8")) if caminho.exists() else {"arquivos": {}}


def ingerir(pasta_raw: Path = RAW, pasta_bronze: Path = BRONZE, incremental: bool = False) -> dict:
    """
    raw -> bronze. Com incremental=True, só processa arquivos novos ou alterados (hash SHA-256
    guardado em data/estado/ingestao.json) e regrava apenas as partições (datas locais) afetadas.
    Como cada arquivo é um dia UTC e a partição é o dia local (UTC-3), uma partição local D
    recebe linhas dos arquivos D e D+1: os dois são relidos para a partição sair completa.
    Rodar duas vezes seguidas não muda nada (idempotente).
    """
    arquivos = sorted(pasta_raw.glob("telemetria_*.csv.gz"))
    if not arquivos:
        raise FileNotFoundError(f"Nenhum arquivo bruto em {pasta_raw}")
    arq_estado = pasta_bronze.parent / "estado" / "ingestao.json"
    estado = _ler_estado(arq_estado) if incremental else {"arquivos": {}}
    hashes = {a.name: _hash(a) for a in arquivos}
    novos = [a for a in arquivos if estado["arquivos"].get(a.name) != hashes[a.name]]
    if incremental and not novos:
        log.info("Ingestão incremental: nada novo em %s", pasta_raw)
        return {"arquivos": 0, "linhas_bronze": 0, "linhas_quarentena": 0, "veiculos": 0,
                "modo": "incremental", "particoes_regravadas": []}
    if incremental:
        dia = lambda a: pd.Timestamp(a.name[11:21])                                 # noqa: E731
        datas_locais = {dia(a) - pd.Timedelta(days=k) for a in novos for k in (0, 1)}
        processar = [a for a in arquivos if any(dia(a) - d in (pd.Timedelta(0), pd.Timedelta(days=1))
                                                for d in datas_locais)]
    else:
        processar = arquivos

    partes, quarentenas, de_para = [], [], {}
    agora = pd.Timestamp.now(tz="UTC")
    for arq in processar:
        bruto = pd.read_csv(arq, dtype={"placa": "string", "motorista_id": "string", "ts": "string"})
        ok, q = validar_contrato(bruto)
        quarentenas.append(q.assign(arquivo_origem=arq.name))
        for placa in ok["placa"].unique():
            de_para.setdefault(("placa", placa), pseudonimizar(placa, "V"))
        for mot in ok["motorista_id"].unique():
            de_para.setdefault(("motorista", mot), pseudonimizar(mot, "D"))
        ok = ok.assign(
            veiculo_id=ok["placa"].map(lambda p: de_para[("placa", p)]),
            motorista_id=ok["motorista_id"].map(lambda m: de_para[("motorista", m)]),
            arquivo_origem=arq.name,
            ingerido_em=agora,
        ).drop(columns=["placa"])
        partes.append(ok)

    bronze = pd.concat(partes, ignore_index=True)
    bronze["satelites"] = bronze["satelites"].astype("int16")
    bronze["ignicao"] = bronze["ignicao"].astype("int8")
    bronze["data"] = bronze["ts"].dt.tz_convert(FUSO_LOCAL).dt.date.astype(str)
    if incremental:
        bronze = bronze[pd.to_datetime(bronze["data"]).isin(datas_locais)]
    pasta_bronze.mkdir(parents=True, exist_ok=True)
    destino = pasta_bronze / "telemetria"
    if not incremental and destino.exists():      # carga completa: não deixa partição de carga antiga para trás
        shutil.rmtree(destino)
    bronze.to_parquet(destino, partition_cols=["data"], index=False,
                      existing_data_behavior="delete_matching")

    q = pd.concat(quarentenas, ignore_index=True)
    q_novas = q.drop(columns=["placa", "motorista_id"], errors="ignore")
    arq_q = pasta_bronze / "quarentena.parquet"
    if incremental and arq_q.exists():             # mantém a quarentena dos arquivos que não foram relidos
        antiga = pd.read_parquet(arq_q)
        antiga = antiga[~antiga["arquivo_origem"].isin([a.name for a in processar])]
        q_novas = pd.concat([d for d in (antiga, q_novas) if len(d)] or [q_novas], ignore_index=True)
    if len(q_novas):
        q_novas.to_parquet(arq_q, index=False)
    else:
        arq_q.unlink(missing_ok=True)

    # Cofre: de-para fora do lake (em produção: cofre de segredos / tabela com acesso restrito)
    cofre = pasta_bronze.parent / "cofre"
    cofre.mkdir(exist_ok=True)
    dp = pd.DataFrame([(k[0], k[1], v) for k, v in de_para.items()], columns=["tipo", "original", "pseudonimo"])
    if incremental and (cofre / "de_para.csv").exists():
        dp = pd.concat([pd.read_csv(cofre / "de_para.csv"), dp]).drop_duplicates(["tipo", "original"])
    dp.to_csv(cofre / "de_para.csv", index=False)

    estado["arquivos"].update({a.name: hashes[a.name] for a in processar})
    estado["atualizado_em"] = agora.isoformat()
    arq_estado.parent.mkdir(parents=True, exist_ok=True)
    arq_estado.write_text(json.dumps(estado, indent=2), encoding="utf-8")

    resumo = {"arquivos": len(processar), "linhas_bronze": int(len(bronze)),
              "linhas_quarentena": int(len(q)),
              "veiculos": int(bronze["veiculo_id"].nunique()),
              "modo": "incremental" if incremental else "completo",
              "particoes_regravadas": sorted(bronze["data"].unique().tolist())}
    log.info("Ingestão: %s", {k: v for k, v in resumo.items() if k != "particoes_regravadas"})
    return resumo


def ler_bronze(pasta_bronze: Path = BRONZE) -> pd.DataFrame:
    df = pd.read_parquet(pasta_bronze / "telemetria")
    df["data"] = df["data"].astype(str)
    return df
