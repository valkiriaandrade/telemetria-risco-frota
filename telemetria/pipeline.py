"""
Pipeline de ponta a ponta.

    python -m telemetria.pipeline                 # simula a frota e roda tudo
    python -m telemetria.pipeline --veiculos 30 --dias 20
    python -m telemetria.pipeline --sem-simular   # reprocessa o que estiver em data/raw
    python -m telemetria.pipeline --sem-simular --incremental   # só arquivos novos/alterados

Camadas:
  fonte   o "fornecedor": API do rastreador simulada (fonte_api.py), paginada e com falhas
  raw     CSV.gz por dia, extraído da API com retry/backoff (extracao.py)
  bronze  Parquet particionado por data, tipado, pseudonimizado
  silver  pontos limpos + suavizados, com viagem/parada
  gold    viagens, paradas, eventos, zonas H3, score, anomalias, alertas, cercas (GeoPackage)
Extras: ClickHouse (chdb) sobre silver/gold e map matching nas ruas reais do OSM (Ipiranga).
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import pandas as pd

from . import (agrupamentos, anomalias, avaliacao, cercas, eventos, extracao, grades, ingestao, limpeza, score,
               seguranca, sinistros, viagens, zonas)
from .config import FUSO_LOCAL, GOLD, RELATORIO, SILVER, DADOS
from .lgpd import pseudonimizar
from .simulador import simular

log = logging.getLogger("telemetria")


def _etapa(nome):
    class _T:
        def __enter__(self):
            self.t = time.perf_counter()
            log.info("▶ %s", nome)

        def __exit__(self, *a):
            log.info("  %s concluída em %.1f s", nome, time.perf_counter() - self.t)
    return _T()


def _limpar_simulacao_anterior():
    """Frota nova, extração do zero: senão a marca d'água antiga mantém no raw dias de outra simulação."""
    for pasta in (DADOS / "fonte_rastreador", DADOS / "raw"):
        for arq in pasta.glob("telemetria_*.csv.gz"):
            arq.unlink()
    for nome in ("extracao.json", "ingestao.json"):
        (DADOS / "estado" / nome).unlink(missing_ok=True)


def _extrair_da_api_simulada(pct_falha=0.05):
    """Sobe a API do fornecedor em processo (TestClient do FastAPI) e extrai como seria via HTTP."""
    from fastapi.testclient import TestClient
    from . import fonte_api
    fonte_api._dia.cache_clear()
    fonte_api.configurar_falhas(pct_503=pct_falha, pct_429=pct_falha / 2, seed=1)
    with TestClient(fonte_api.app, headers={"Authorization": f"Bearer {fonte_api.TOKEN}"}) as c:
        res = extracao.extrair(c, dormir=lambda s: time.sleep(min(s, 0.2)))
    fonte_api.configurar_falhas(0, 0)
    return res


def rodar(n_veiculos=15, n_dias=10, seed=42, simular_dados=True, gerar_mapas=True, incremental=False,
          com_osm=True, com_clickhouse=True) -> dict:
    for p in (SILVER, GOLD, RELATORIO):
        p.mkdir(parents=True, exist_ok=True)
    gab = None
    if simular_dados:
        _limpar_simulacao_anterior()
        with _etapa("simulação da frota"):
            raw, gab = simular(n_veiculos=n_veiculos, n_dias=n_dias, seed=seed)
            ingestao.salvar_raw(raw, DADOS / "fonte_rastreador")     # o que o fornecedor tem
            gab_dir = DADOS / "gabarito"
            gab_dir.mkdir(exist_ok=True)
            for k, df in gab.items():
                df.to_parquet(gab_dir / f"{k}.parquet", index=False)

    resumo_ext = None
    if simular_dados:
        with _etapa("extração da API do rastreador (fonte -> raw)"):
            resumo_ext = _extrair_da_api_simulada()

    with _etapa("ingestão (raw -> bronze)"):
        resumo_ing = ingestao.ingerir(incremental=incremental)
        bronze = ingestao.ler_bronze()

    with _etapa("limpeza (bronze -> silver)"):
        silver, qualidade, descartados = limpeza.limpar(bronze)
        qualidade.to_csv(RELATORIO / "qualidade_dados.csv", index=False)

    with _etapa("viagens e paradas"):
        pontos, paradas = viagens.segmentar(silver)
        pontos.to_parquet(SILVER / "pontos.parquet", index=False)

    with _etapa("eventos e métricas por viagem"):
        p_viagem, ev = eventos.detectar_eventos(pontos)
        tab_viagens = eventos.metricas_viagem(p_viagem, ev)

    with _etapa("zonas de risco H3"):
        tab_zonas = zonas.zonas_de_risco(p_viagem, ev)
        km_zona = zonas.km_em_zona_de_risco(p_viagem, tab_zonas)

    with _etapa("pontos críticos por densidade (DBSCAN e HDBSCAN)"):
        ev_db = agrupamentos.agrupar_eventos(ev, "dbscan")
        ev_hdb = agrupamentos.agrupar_eventos(ev, "hdbscan")
        cl_db = agrupamentos.resumo_clusters(ev_db)
        cl_hdb = agrupamentos.resumo_clusters(ev_hdb)
        tab_clusters = pd.concat([cl_db, cl_hdb], ignore_index=True)
        kdist = agrupamentos.k_distancia(ev[ev["tipo"].isin(agrupamentos.TIPOS)])
        resumo_clusters = {
            m: {"pontos_criticos": int(len(cl)),
                "pct_eventos_em_cluster": round(100 * float((e_["cluster"] >= 0).mean()), 1),
                "pct_concorda_com_h3_alto": round(agrupamentos.comparar_com_h3(cl, tab_zonas), 1)}
            for m, cl, e_ in [("dbscan", cl_db, ev_db), ("hdbscan", cl_hdb, ev_hdb)]}

    with _etapa("anomalias (DBSCAN de paradas + Isolation Forest)"):
        paradas = anomalias.agrupar_paradas(paradas)
        tab_anom = anomalias.viagens_anomalas(tab_viagens, paradas)

    with _etapa("alertas de segurança (roubo/furto)"):
        tab_alertas = seguranca.alertas(pontos)
        tab_ocorr = seguranca.ocorrencias(tab_alertas)

    with _etapa("cercas eletrônicas (GeoPandas) e exportação GeoPackage"):
        tab_cercas = cercas.cercas_de_base(paradas)
        tab_alertas_cerca = cercas.alertas_de_cerca(pontos, tab_cercas)
        gpkg = cercas.exportar(GOLD / "geo", tab_cercas, tab_zonas, tab_clusters)

    with _etapa("H3 x S2 x Geohash"):
        hs = gab["hotspots"] if gab is not None else None
        tab_grades = grades.comparar(ev, hs)
        tab_grades.to_csv(RELATORIO / "grades_h3_s2_geohash.csv", index=False)

    with _etapa("score de risco por motorista"):
        tab_score = score.score_motoristas(tab_viagens, km_zona)

    with _etapa("sinistros: GLM Poisson, Gama e Tweedie (carteira sintética)"):
        dias_obs = max(1, pd.to_datetime(tab_viagens["inicio"]).dt.tz_convert(FUSO_LOCAL).dt.date.nunique())
        res_sin, tab_sin, decis_sin, coef_sin = sinistros.avaliar(tab_score, n_dias=dias_obs)
        res_sin["coeficientes"] = coef_sin.to_dict(orient="records")

    with _etapa("gravação da camada gold"):
        tab_anom.to_parquet(GOLD / "viagens.parquet", index=False)
        paradas.to_parquet(GOLD / "paradas.parquet", index=False)
        ev.to_parquet(GOLD / "eventos.parquet", index=False)
        tab_zonas.to_parquet(GOLD / "zonas_h3.parquet", index=False)
        tab_score.to_parquet(GOLD / "score_motoristas.parquet", index=False)
        tab_sin.to_parquet(GOLD / "sinistro_esperado_motoristas.parquet", index=False)
        tab_alertas.to_parquet(GOLD / "alertas_seguranca.parquet", index=False)
        tab_clusters.to_parquet(GOLD / "pontos_criticos.parquet", index=False)
        tab_ocorr.to_parquet(GOLD / "ocorrencias_seguranca.parquet", index=False)
        tab_alertas_cerca.to_parquet(GOLD / "alertas_cerca.parquet", index=False)
        tab_cercas.to_wkb().to_parquet(GOLD / "cercas_base.parquet", index=False)
        p_viagem[["veiculo_id", "motorista_id", "viagem_id", "ts", "lat", "lon", "lat_suave",
                  "lon_suave", "velocidade_kmh", "acel_ms2", "limite_kmh", "em_excesso"]] \
            .to_parquet(SILVER / "pontos_viagem.parquet", index=False)

    extras = {"geopackage": gpkg.relative_to(DADOS.parent).as_posix(), "grades": tab_grades.to_dict(orient="records")}
    if com_clickhouse:
        try:
            from . import clickhouse_carga
            with _etapa("ClickHouse (chdb): esquema, materialized view e consultas"):
                ch = clickhouse_carga.rodar_chdb()
                extras["clickhouse"] = {"linhas": ch["_linhas"].to_dict(orient="records"),
                                        "top_hexagonos_freada": ch["freadas_por_hexagono"].head(3).to_dict(orient="records")}
        except ImportError:
            log.warning("chdb não instalado: etapa ClickHouse pulada")
    osm_pts = None
    if com_osm:
        try:
            from . import osm
            with _etapa("OpenStreetMap: map matching HMM nas ruas reais do Ipiranga"):
                osm_arq = RELATORIO / "osm_map_matching_pontos.parquet"
                extras["osm_map_matching"] = osm.avaliar(n_viagens=30, salvar=osm_arq)
                osm_pts = osm_arq
        except Exception as e:                                   # sem internet e sem cache: segue sem
            log.warning("etapa OSM pulada: %s", e)

    resultado = {"extracao": resumo_ext, "ingestao": resumo_ing,
                 "qualidade": qualidade.to_dict(orient="records"),
                 "pontos_criticos": resumo_clusters,
                 "gold": {"viagens": len(tab_viagens), "paradas": len(paradas), "eventos": len(ev),
                          "hexagonos": len(tab_zonas), "motoristas": len(tab_score),
                          "alertas_seguranca": len(tab_alertas),
                          "ocorrencias_seguranca": len(tab_ocorr), "cercas": len(tab_cercas),
                          "alertas_cerca": len(tab_alertas_cerca)},
                 "sinistros": res_sin,
                 "extras": extras}

    if gab is None:
        gab_dir = DADOS / "gabarito"
        if gab_dir.exists():
            gab = {f.stem: pd.read_parquet(f) for f in gab_dir.glob("*.parquet")}
    if gab is not None and not {pseudonimizar(x, "V") for x in gab["motoristas"]["placa"]} >= set(pontos["veiculo_id"]):
        log.warning("o gabarito em data/gabarito não é desta frota: validação pulada")
        gab = None
    if gab is not None:
        with _etapa("avaliação contra o gabarito"):
            resultado["validacao"] = avaliacao.avaliar(gab, descartados, tab_viagens, ev,
                                                      tab_zonas, tab_score, tab_anom, tab_alertas,
                                                      tab_clusters)
            resultado["validacao"]["posicao_e_vias"] = avaliacao.avaliar_posicao_e_vias(gab, pontos, p_viagem)
            resultado["validacao"]["cercas"] = avaliacao.avaliar_cercas(gab, tab_alertas_cerca)
            resultado["validacao"]["score"].update(avaliacao.avaliar_glm_sinistros(gab, tab_sin))

    (RELATORIO / "resultado.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False,
                                                         default=str), encoding="utf-8")
    if gerar_mapas:
        from . import mapas
        with _etapa("mapas e figuras"):
            mapas.gerar_tudo(p_viagem, ev, tab_zonas, tab_score, tab_anom, descartados, gab, tab_alertas,
                             pontos, ev_db, ev_hdb, kdist, cercas=tab_cercas, alertas_cerca=tab_alertas_cerca,
                             osm_pts=osm_pts,
                             val_suavizacao=resultado.get("validacao", {}).get("posicao_e_vias", {}).get("suavizacao_gps"))
            sinistros.figura(decis_sin, coef_sin, res_sin, mapas.FIG / "12_glm_sinistros.png")
    return resultado


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--veiculos", type=int, default=15)
    ap.add_argument("--dias", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sem-simular", action="store_true")
    ap.add_argument("--sem-mapas", action="store_true")
    ap.add_argument("--incremental", action="store_true", help="ingere só arquivos raw novos/alterados")
    ap.add_argument("--sem-osm", action="store_true", help="pula o map matching nas ruas reais do OSM")
    ap.add_argument("--sem-clickhouse", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    res = rodar(a.veiculos, a.dias, a.seed, not a.sem_simular, not a.sem_mapas, a.incremental,
                not a.sem_osm, not a.sem_clickhouse)
    print(json.dumps(res.get("validacao", {}), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
