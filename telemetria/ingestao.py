"""
Ingestão: arquivos brutos da API do rastreador -> camada bronze em Parquet particionado.

Regras da bronze: tipos corretos, contrato de dados validado, identificadores
pseudonimizados, metadados de linhagem (arquivo de origem e hora da ingestão).
Linhas que quebram o contrato vão para quarentena em vez de derrubar o pipeline.
"""
from __future__ import annotations

import logging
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
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    for c in ["lat", "lon", "velocidade_kmh", "direcao", "hdop", "satelites", "ignicao"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    motivo = pd.Series("", index=df.index)
    motivo[df["ts"].isna()] = "ts_invalido"
    motivo[(motivo == "") & df[["lat", "lon"]].isna().any(axis=1)] = "coordenada_nula"
    motivo[(motivo == "") & ~df["lat"].between(-90, 90)] = "lat_fora_do_intervalo"
    motivo[(motivo == "") & ~df["lon"].between(-180, 180)] = "lon_fora_do_intervalo"
    motivo[(motivo == "") & (df["velocidade_kmh"] < 0)] = "velocidade_negativa"
    motivo[(motivo == "") & ~(df["hdop"] > 0)] = "hdop_invalido"
    motivo[(motivo == "") & (df["placa"].isna() | df["motorista_id"].isna())] = "sem_identificador"
    quarentena = df[motivo != ""].assign(motivo=motivo[motivo != ""])
    return df[motivo == ""], quarentena


def ingerir(pasta_raw: Path = RAW, pasta_bronze: Path = BRONZE) -> dict:
    arquivos = sorted(pasta_raw.glob("telemetria_*.csv.gz"))
    if not arquivos:
        raise FileNotFoundError(f"Nenhum arquivo bruto em {pasta_raw}")
    partes, quarentenas, de_para = [], [], {}
    agora = pd.Timestamp.now(tz="UTC")
    for arq in arquivos:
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
    pasta_bronze.mkdir(parents=True, exist_ok=True)
    destino = pasta_bronze / "telemetria"
    bronze.to_parquet(destino, partition_cols=["data"], index=False,
                      existing_data_behavior="delete_matching")

    q = pd.concat(quarentenas, ignore_index=True)
    if len(q):
        q.drop(columns=["placa", "motorista_id"], errors="ignore").to_parquet(
            pasta_bronze / "quarentena.parquet", index=False)

    # Cofre: de-para fora do lake (em produção: cofre de segredos / tabela com acesso restrito)
    cofre = pasta_bronze.parent / "cofre"
    cofre.mkdir(exist_ok=True)
    pd.DataFrame([(k[0], k[1], v) for k, v in de_para.items()],
                 columns=["tipo", "original", "pseudonimo"]).to_csv(cofre / "de_para.csv", index=False)

    resumo = {"arquivos": len(arquivos), "linhas_bronze": int(len(bronze)),
              "linhas_quarentena": int(len(q)),
              "veiculos": int(bronze["veiculo_id"].nunique())}
    log.info("Ingestão: %s", resumo)
    return resumo


def ler_bronze(pasta_bronze: Path = BRONZE) -> pd.DataFrame:
    df = pd.read_parquet(pasta_bronze / "telemetria")
    df["data"] = df["data"].astype(str)
    return df
