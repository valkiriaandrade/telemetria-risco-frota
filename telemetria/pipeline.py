"""
Pipeline de ponta a ponta.

    python -m telemetria.pipeline                 # simula a frota e roda tudo
    python -m telemetria.pipeline --veiculos 30 --dias 20
    python -m telemetria.pipeline --sem-simular   # reprocessa o que estiver em data/raw

Camadas:
  raw     CSV.gz por dia, como chega da API do rastreador
  bronze  Parquet particionado por data, tipado, pseudonimizado
  silver  pontos limpos + suavizados, com viagem/parada
  gold    viagens, paradas, eventos, zonas H3, score por motorista, anomalias
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import pandas as pd

from . import agrupamentos, anomalias, avaliacao, eventos, ingestao, limpeza, score, seguranca, viagens, zonas
from .config import GOLD, RELATORIO, SILVER, DADOS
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


def rodar(n_veiculos=15, n_dias=10, seed=42, simular_dados=True, gerar_mapas=True) -> dict:
    for p in (SILVER, GOLD, RELATORIO):
        p.mkdir(parents=True, exist_ok=True)
    gab = None
    if simular_dados:
        with _etapa("simulação da frota"):
            raw, gab = simular(n_veiculos=n_veiculos, n_dias=n_dias, seed=seed)
            ingestao.salvar_raw(raw)
            gab_dir = DADOS / "gabarito"
            gab_dir.mkdir(exist_ok=True)
            for k, df in gab.items():
                df.to_parquet(gab_dir / f"{k}.parquet", index=False)

    with _etapa("ingestão (raw -> bronze)"):
        resumo_ing = ingestao.ingerir()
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

    with _etapa("score de risco por motorista"):
        tab_score = score.score_motoristas(tab_viagens, km_zona)

    with _etapa("gravação da camada gold"):
        tab_anom.to_parquet(GOLD / "viagens.parquet", index=False)
        paradas.to_parquet(GOLD / "paradas.parquet", index=False)
        ev.to_parquet(GOLD / "eventos.parquet", index=False)
        tab_zonas.to_parquet(GOLD / "zonas_h3.parquet", index=False)
        tab_score.to_parquet(GOLD / "score_motoristas.parquet", index=False)
        tab_alertas.to_parquet(GOLD / "alertas_seguranca.parquet", index=False)
        tab_clusters.to_parquet(GOLD / "pontos_criticos.parquet", index=False)
        tab_ocorr.to_parquet(GOLD / "ocorrencias_seguranca.parquet", index=False)
        p_viagem[["veiculo_id", "motorista_id", "viagem_id", "ts", "lat", "lon", "lat_suave",
                  "lon_suave", "velocidade_kmh", "acel_ms2", "limite_kmh", "em_excesso"]] \
            .to_parquet(SILVER / "pontos_viagem.parquet", index=False)

    resultado = {"ingestao": resumo_ing,
                 "qualidade": qualidade.to_dict(orient="records"),
                 "pontos_criticos": resumo_clusters,
                 "gold": {"viagens": len(tab_viagens), "paradas": len(paradas), "eventos": len(ev),
                          "hexagonos": len(tab_zonas), "motoristas": len(tab_score),
                          "alertas_seguranca": len(tab_alertas),
                          "ocorrencias_seguranca": len(tab_ocorr)}}

    if gab is None:
        gab_dir = DADOS / "gabarito"
        if gab_dir.exists():
            gab = {f.stem: pd.read_parquet(f) for f in gab_dir.glob("*.parquet")}
    if gab is not None:
        with _etapa("avaliação contra o gabarito"):
            resultado["validacao"] = avaliacao.avaliar(gab, descartados, tab_viagens, ev,
                                                      tab_zonas, tab_score, tab_anom, tab_alertas,
                                                      tab_clusters)

    (RELATORIO / "resultado.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False,
                                                         default=str), encoding="utf-8")
    if gerar_mapas:
        from . import mapas
        with _etapa("mapas e figuras"):
            mapas.gerar_tudo(p_viagem, ev, tab_zonas, tab_score, tab_anom, descartados, gab, tab_alertas,
                             pontos, ev_db, ev_hdb, kdist)
    return resultado


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--veiculos", type=int, default=15)
    ap.add_argument("--dias", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sem-simular", action="store_true")
    ap.add_argument("--sem-mapas", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    res = rodar(a.veiculos, a.dias, a.seed, not a.sem_simular, not a.sem_mapas)
    print(json.dumps(res.get("validacao", {}), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
