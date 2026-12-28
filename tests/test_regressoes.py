"""Casos de borda que já falharam: cada teste reproduz um defeito corrigido."""
import httpx
import numpy as np
import pandas as pd
import pytest

from telemetria.seguranca import alertas, ocorrencias


def _andando(fabrica, n=20, **kw):
    return fabrica(np.linspace(-23.60, -23.596, n), np.full(n, -46.6), **kw)


def test_silencio_alerta_sem_esperar_o_sinal_voltar(fabrica_pontos):
    sumiu = _andando(fabrica_pontos, veic="V1")
    ativo = _andando(fabrica_pontos, n=400, veic="V2")          # a frota segue transmitindo
    a = alertas(pd.concat([sumiu, ativo], ignore_index=True))
    assert a["tipo"].tolist() == ["silencio_em_movimento"] and a["veiculo_id"].tolist() == ["V1"]
    assert (a["ts_alerta"] - sumiu["ts"].max()).iloc[0] == pd.Timedelta(seconds=200)
    assert ocorrencias(a)["prioridade"].notna().all()


def test_reboque_alerta_so_depois_de_300_m(fabrica_pontos):
    lat = np.linspace(-23.60, -23.58, 100)                      # ~22 m por ponto: 300 m no 14º intervalo
    df = fabrica_pontos(lat, np.full(100, -46.6), vel=np.full(100, 40.0), ign=np.zeros(100, int))
    a = alertas(df).iloc[0]
    assert 26 <= (a["ts_alerta"] - a["ts_inicio"]).total_seconds() <= 30


def test_reboque_com_transmissao_a_cada_60_s(fabrica_pontos):
    df = fabrica_pontos(np.linspace(-23.60, -23.55, 12), np.full(12, -46.6), passo=60,
                        vel=np.full(12, 30.0), ign=np.zeros(12, int))
    assert "movimento_sem_ignicao" in set(alertas(df)["tipo"])


def test_dia_sem_alerta_mantem_o_esquema(fabrica_pontos):
    cheio = ocorrencias(alertas(fabrica_pontos(np.linspace(-23.60, -23.58, 100), np.full(100, -46.6),
                                               ign=np.zeros(100, int))))
    vazio = ocorrencias(alertas(fabrica_pontos(np.full(50, -23.6), np.full(50, -46.6), vel=np.zeros(50))))
    assert len(vazio) == 0 and set(vazio.columns) == set(cheio.columns)


def test_episodio_termina_na_lacuna_de_sinal():
    from telemetria.eventos import _episodios
    t = np.array([0, 2, 4, 6, 1000, 1002, 1004, 1006])
    assert _episodios(np.ones(8, bool), t, np.zeros(8), 6) == [(0, 3), (4, 7)]


def _bruto(ts, **kw):
    return pd.DataFrame({"placa": "ABC1D23", "motorista_id": "M001", "ts": ts, "lat": -23.6, "lon": -46.6,
                         "velocidade_kmh": 30.0, "direcao": 0.0, "hdop": 1.0, "satelites": 10, "ignicao": 1, **kw})


def test_contrato_aceita_milissegundos_e_barra_sensor_nulo():
    from telemetria.ingestao import validar_contrato
    ok, q = validar_contrato(_bruto(["2026-11-03T12:00:00Z", "2026-11-03T12:00:02.500Z"]))
    assert len(ok) == 2 and q.empty
    ok, q = validar_contrato(_bruto(["2026-11-03T12:00:00Z"] * 3, ignicao=[1, None, 1],
                                    velocidade_kmh=[30.0, 30.0, None]))
    assert len(ok) == 1 and sorted(q["motivo"]) == ["sensor_nulo", "velocidade_invalida"]


def test_carga_completa_apaga_particao_antiga_e_incremental_guarda_quarentena(tmp_path):
    from telemetria import ingestao
    raw, bronze = tmp_path / "raw", tmp_path / "lake" / "bronze"
    raw.mkdir()

    def grava(dia, **kw):
        _bruto([f"{dia}T12:00:0{s}Z" for s in range(3)], **kw).to_csv(raw / f"telemetria_{dia}.csv.gz", index=False)
    grava("2026-11-03", hdop=[1.0, 1.0, -1.0])
    grava("2026-11-08")
    ingestao.ingerir(raw, bronze)
    grava("2026-11-08", hdop=[1.0, 0.0, 1.0])
    ingestao.ingerir(raw, bronze, incremental=True)
    q = pd.read_parquet(bronze / "quarentena.parquet")
    assert q["arquivo_origem"].nunique() == 2                   # a do dia 3 não foi sobrescrita
    (raw / "telemetria_2026-11-03.csv.gz").unlink()
    ingestao.ingerir(raw, bronze)
    assert set(ingestao.ler_bronze(bronze)["data"]) == {"2026-11-08"}


def test_retry_after_em_formato_de_data():
    from telemetria import extracao
    respostas = iter([httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}),
                      httpx.Response(200, json=["ok"])])
    c = httpx.Client(base_url="http://f", transport=httpx.MockTransport(lambda r: next(respostas)))
    assert extracao._get(c, "/v1/dias", dormir=lambda s: None) == ["ok"]


def test_hdbscan_nao_depende_da_ordem_das_linhas():
    from telemetria.agrupamentos import agrupar_eventos, k_distancia
    rng = np.random.default_rng(0)
    # coordenadas arredondadas produzem muitas distâncias empatadas
    ev = pd.DataFrame({"lat": np.round(-23.6 + rng.normal(0, .004, 300), 4), "tipo": "freada_brusca",
                       "lon": np.round(-46.6 + rng.normal(0, .004, 300), 4), "t": np.arange(300)})
    ref = agrupar_eventos(ev, "hdbscan").sort_index()["cluster"]
    for s in range(3):
        pd.testing.assert_series_equal(agrupar_eventos(ev.sample(frac=1, random_state=s), "hdbscan")
                                       .sort_index()["cluster"], ref)
    poucos = agrupar_eventos(ev.head(3), "hdbscan")             # menos eventos que o mínimo do cluster
    assert (poucos["cluster"] == -1).all() and len(k_distancia(ev.head(3))) == 3


def test_zonas_sem_nenhum_evento_ficam_baixas(fabrica_pontos):
    from telemetria.zonas import zonas_de_risco
    p = pd.concat([fabrica_pontos(np.full(50, -23.6), np.full(50, -46.6), veic=f"V{i}") for i in range(3)])
    p = p.assign(dist_m=200.0, em_excesso=False)
    z = zonas_de_risco(p, pd.DataFrame({"tipo": [], "lat": [], "lon": []}))
    assert z["nivel"].tolist() == ["baixo"] and z["risco_relativo"].tolist() == [1.0]


def test_anomalias_com_um_motorista_e_sem_local_habitual():
    from telemetria.anomalias import viagens_anomalas
    n = 30
    v = pd.DataFrame({"viagem_id": range(n), "motorista_id": "D1", "hora_inicio": np.linspace(8, 18, n),
                      "km": 5.0, "km_noturno": 0.0, "duracao_min": np.linspace(10, 20, n), "vel_media_kmh": 25.0,
                      "vel_max_kmh": 50.0, "pct_tempo_excesso": 0.0, "n_freada_brusca": 0,
                      "lat_fim": -23.6, "lon_fim": -46.6})
    r = viagens_anomalas(v, pd.DataFrame({"lat": [-23.6], "lon": [-46.6], "local_habitual": [False]}))
    assert r["raridade_horario"].notna().all() and (r["fim_em_local_raro"] == 1).all()


def test_ordem_de_geotoh3_segue_o_motor():
    import h3
    from telemetria.clickhouse_carga import _na_ordem_do_h3
    sql = "SELECT geoToH3(lon, lat, 9)"
    assert _na_ordem_do_h3(sql, h3.latlng_to_cell(-23.6, -46.6, 9)) == sql
    assert _na_ordem_do_h3(sql, h3.latlng_to_cell(-46.6, -23.6, 9)) == "SELECT geoToH3(lat, lon, 9)"


def test_nova_simulacao_descarta_o_estado_antigo(tmp_path, monkeypatch):
    from telemetria import pipeline
    monkeypatch.setattr(pipeline, "DADOS", tmp_path)
    for nome in ["raw/telemetria_2026-11-03.csv.gz", "raw/outro.txt", "estado/extracao.json", "estado/ingestao.json"]:
        (tmp_path / nome).parent.mkdir(exist_ok=True)
        (tmp_path / nome).write_text("{}")
    pipeline._limpar_simulacao_anterior()
    assert [f.name for f in tmp_path.rglob("*.*") if f.is_file()] == ["outro.txt"]


@pytest.fixture
def mapa_minimo(fabrica_pontos, tmp_path):
    """Mapa com um guincho (sinal contínuo) e um bloqueador de sinal (uma lacuna)."""
    from telemetria import mapas
    n = 100
    guincho = fabrica_pontos(np.linspace(-23.60, -23.58, n), np.full(n, -46.60), ign=np.zeros(n, int), veic="V1")
    antes = _andando(fabrica_pontos, veic="V2")
    depois = fabrica_pontos(np.linspace(-23.57, -23.569, 20), np.full(20, -46.6), veic="V2",
                            t0=int(antes["t"].max()) + 900)
    p = pd.concat([guincho, antes, depois], ignore_index=True).assign(
        viagem_id=lambda d: d["veiculo_id"], limite_kmh=40.0, em_excesso=False)
    a = alertas(p)
    zonas = pd.DataFrame({"h3": ["89a8100c0c3ffff"], "nivel": ["sem_dados_suficientes"]})
    anom = pd.DataFrame({"viagem_id": ["V1"], "anomala": [False]})
    ev = pd.DataFrame({"tipo": [], "lat": [], "lon": []})
    desc = pd.DataFrame({"motivo_descarte": [], "lat": [], "lon": [], "hdop": []})
    return a, mapas.mapa_zonas(p, ev, zonas, anom, desc, destino=tmp_path / "m.html", alertas=a,
                               pontos=p).read_text(encoding="utf-8")


def test_mapa_so_traceja_quem_perdeu_o_sinal(mapa_minimo):
    a, html = mapa_minimo
    assert set(a["tipo"]) == {"movimento_sem_ignicao", "silencio_em_movimento", "reaparecimento_distante"}
    assert html.count("sem sinal: reapareceu a") == 1
    assert '<html lang="pt-BR">' in html and "<title>Mapa de risco" in html and "user-scalable=no" not in html
