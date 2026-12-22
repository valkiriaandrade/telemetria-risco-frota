"""Teste de ponta a ponta: roda o pipeline pequeno numa pasta temporária e consulta a API."""
import importlib
import importlib.util

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def pipeline_pequeno(tmp_path_factory):
    import telemetria.config as cfg
    base = tmp_path_factory.mktemp("lake")
    antigos = {k: getattr(cfg, k) for k in ["DADOS", "RAW", "BRONZE", "SILVER", "GOLD", "RELATORIO"]}
    cfg.DADOS, cfg.RAW, cfg.BRONZE = base, base / "raw", base / "bronze"
    cfg.SILVER, cfg.GOLD, cfg.RELATORIO = base / "silver", base / "gold", base / "relatorio"
    import telemetria.clickhouse_carga as ch
    import telemetria.extracao as ext
    import telemetria.fonte_api as fonte
    import telemetria.ingestao as ing
    import telemetria.pipeline as pipe
    modulos = [ing, ext, fonte, ch, pipe]
    for m in modulos:
        importlib.reload(m)
    res = pipe.rodar(n_veiculos=6, n_dias=4, seed=7, gerar_mapas=False, com_osm=False)
    yield cfg, res
    for k, v in antigos.items():
        setattr(cfg, k, v)
    for m in modulos:
        importlib.reload(m)


def test_pipeline_gera_gold_com_contrato(pipeline_pequeno):
    import pandas as pd
    cfg, res = pipeline_pequeno
    for nome in ["viagens", "eventos", "zonas_h3", "score_motoristas", "paradas"]:
        assert (cfg.GOLD / f"{nome}.parquet").exists()
    v = pd.read_parquet(cfg.GOLD / "viagens.parquet")
    assert v["viagem_id"].is_unique
    assert (v["km"] > 0).all() and (v["duracao_min"] > 0).all()
    assert (v["fim"] >= v["inicio"]).all()
    s = pd.read_parquet(cfg.GOLD / "score_motoristas.parquet")
    assert s["score_risco"].between(0, 100).all()
    # LGPD: nenhuma placa original na gold
    assert not v["veiculo_id"].str.match(r"^[A-Z]{3}\d[A-Z]\d{2}$").any()
    assert res["validacao"]["viagens"]["recall"] > 0.9


def test_api(pipeline_pequeno):
    cfg, _ = pipeline_pequeno
    import telemetria.api as api
    api.GOLD = cfg.GOLD
    c = TestClient(api.app)
    assert c.get("/saude").json()["status"] == "ok"
    ranking = c.get("/motoristas").json()
    assert len(ranking) == 6
    um = c.get(f"/motoristas/{ranking[0]['motorista_id']}").json()
    assert "ultimas_viagens" in um
    geo = c.get("/zonas-risco", params={"nivel": "alto"}).json()
    assert geo["type"] == "FeatureCollection"
    assert c.get("/motoristas/nao-existe").status_code == 404
    assert c.get("/risco-local", params={"lat": -23.585, "lon": -46.625}).status_code == 200


def test_pipeline_extras(pipeline_pequeno):
    """Extração via API com falhas, GeoPackage, cercas e ClickHouse (chdb) saíram do pipeline."""
    cfg, res = pipeline_pequeno
    assert res["extracao"]["linhas"] == res["ingestao"]["linhas_bronze"]
    assert (cfg.GOLD / "geo" / "telemetria.gpkg").exists()
    assert (cfg.GOLD / "alertas_cerca.parquet").exists()
    assert res["gold"]["cercas"] == 6
    if importlib.util.find_spec("chdb") is not None:          # chdb não existe no Windows
        linhas = {r["tabela"]: r["linhas"] for r in res["extras"]["clickhouse"]["linhas"]}
        assert linhas["eventos"] == res["gold"]["eventos"] and linhas["h3_diario"] > 0
    assert res["validacao"]["posicao_e_vias"]["suavizacao_gps"]["kalman_rts"]["rmse_m"] < \
        res["validacao"]["posicao_e_vias"]["suavizacao_gps"]["bruto"]["rmse_m"]
    assert (cfg.GOLD / "sinistro_esperado_motoristas.parquet").exists()
    assert res["sinistros"]["pct_do_gini_possivel"]["glm"] > 80
