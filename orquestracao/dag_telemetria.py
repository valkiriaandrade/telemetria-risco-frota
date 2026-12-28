"""
DAG do Airflow para rodar o pipeline todo dia (não é executado no CI; é o desenho de produção).

    extrair  ->  ingerir_incremental  ->  silver_gold  ->  carregar_clickhouse
                                                      \->  testes_de_qualidade

* `catchup=True` + `data_interval_start`: reprocessar um dia antigo é só limpar a tarefa
  (backfill), porque cada etapa é idempotente (partições regravadas, estado por hash).
* Retries com espera exponencial na extração (a API do fornecedor oscila).
* SLA de 2 h: se o score do dia anterior não sair até 5h, alguém é avisado.
"""
from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow.decorators import dag, task

PADRAO = {"owner": "dados-geo", "retries": 3, "retry_delay": timedelta(minutes=5),
          "retry_exponential_backoff": True, "sla": timedelta(hours=2)}


@dag(dag_id="telemetria_risco_frota", schedule="0 3 * * *",
     start_date=pendulum.datetime(2026, 11, 3, tz="America/Sao_Paulo"),
     catchup=True, max_active_runs=1, default_args=PADRAO, tags=["telemetria", "geo", "risco"])
def telemetria_risco_frota():

    @task
    def extrair(data_interval_start=None):
        import httpx, os
        from telemetria import extracao
        # os arquivos do fornecedor são por dia UTC: o dia local (UTC-3) termina no arquivo do dia seguinte
        ini = data_interval_start.in_timezone("America/Sao_Paulo")
        dias = [ini.to_date_string(), ini.add(days=1).to_date_string()]
        with httpx.Client(base_url=os.environ["TELEMETRIA_API_URL"], timeout=60,
                          headers={"Authorization": f"Bearer {os.environ['TELEMETRIA_API_TOKEN']}"}) as c:
            return extracao.extrair(c, dias=dias)

    @task
    def ingerir_incremental(_):
        from telemetria import ingestao
        return ingestao.ingerir(incremental=True)

    @task
    def silver_gold(_):
        from telemetria.pipeline import rodar
        res = rodar(simular_dados=False, incremental=True, gerar_mapas=False, com_osm=False, com_clickhouse=False)
        return res["gold"]

    @task
    def carregar_clickhouse(_):
        import os
        from telemetria import clickhouse_carga
        clickhouse_carga.carregar_servidor(host=os.environ.get("CLICKHOUSE_HOST", "clickhouse"))

    @task
    def testes_de_qualidade(gold):
        if gold["viagens"] == 0:
            raise ValueError("nenhuma viagem no dia: a extração provavelmente falhou em silêncio")
        return gold

    gold = silver_gold(ingerir_incremental(extrair()))
    carregar_clickhouse(gold)
    testes_de_qualidade(gold)


telemetria_risco_frota()
