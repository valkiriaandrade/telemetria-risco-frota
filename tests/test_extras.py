"""Kalman, map matching HMM, H3 x S2 x Geohash, cercas, extração com retry, ingestão incremental, OSRM, GLM de sinistros."""
import importlib.util
import json

import httpx
import numpy as np
import pandas as pd
import pytest

from telemetria.config import LAT0, LON0
from telemetria.geo import haversine_m, metros_para_latlon


def test_kalman_reduz_erro_do_gps():
    from telemetria.kalman import kalman_trajetorias
    rng = np.random.default_rng(0)
    t = np.arange(0, 300, 2)
    x, y = 10.0 * t, 200 * np.sin(t / 60)                      # anda a 10 m/s com uma curva suave
    lat_v, lon_v = metros_para_latlon(x, y, LAT0, LON0)
    lat, lon = metros_para_latlon(x + rng.normal(0, 6, len(t)), y + rng.normal(0, 6, len(t)), LAT0, LON0)
    df = pd.DataFrame({"veiculo_id": "V1", "t": t, "lat": lat, "lon": lon, "hdop": 2.4})
    kl, ko = kalman_trajetorias(df)
    erro_bruto = np.sqrt(np.mean(haversine_m(lat, lon, lat_v, lon_v) ** 2))
    erro_kf = np.sqrt(np.mean(haversine_m(kl, ko, lat_v, lon_v) ** 2))
    assert erro_kf < 0.6 * erro_bruto


def test_hmm_resolve_cruzamento_pelo_contexto():
    """Indo para o norte na via local x=400 m, o ponto colado no cruzamento com a expressa
    (y=0) continua na via local; o "mais próximo" troca para a expressa e erra o limite."""
    from telemetria.malha import Malha
    m = Malha()
    y = np.arange(-300, 300, 20.0)
    x = 400 + np.where(np.abs(y) < 30, 9.0, 3.0)               # perto do cruzamento, deriva 9 m para leste
    lat, lon = metros_para_latlon(x, y, m.lat0, m.lon0)
    lim_hmm, classe, _ = m.map_matching_hmm(lat, lon, np.zeros(len(y)))
    lim_prox, _, _ = m.map_matching(lat, lon)
    vertical = m.limite_linha(1)                               # coluna 1 = via local (40 km/h)
    assert vertical != m.limite_linha(0)                       # linha 0 = expressa (90 km/h)
    assert (lim_hmm == vertical).all()
    assert (lim_prox != vertical).any()                        # o "mais próximo" erra perto do cruzamento


def test_grades_h3_s2_geohash():
    from telemetria.grades import comparar
    rng = np.random.default_rng(1)
    ev = pd.DataFrame({"tipo": "freada_brusca", "lat": LAT0 + rng.normal(0, 0.01, 300),
                       "lon": LON0 + rng.normal(0, 0.01, 300)})
    tab = comparar(ev)
    assert set(tab["grade"]) == {"h3", "s2", "geohash"}
    h3_9 = tab[(tab["grade"] == "h3") & (tab["resolucao"] == 9)].iloc[0]
    assert 0.09 < h3_9["area_media_km2"] < 0.12 and h3_9["vizinhos"] == 6


def test_cerca_alerta_so_de_madrugada():
    from telemetria.cercas import alertas_de_cerca, cercas_de_base
    from telemetria.geo import segundos_epoca
    base_lat, base_lon = -23.60, -46.60
    paradas = pd.DataFrame({"veiculo_id": "V1", "local_cluster": 0, "duracao_min": [600, 500, 400],
                            "lat": base_lat + np.array([0, 1e-4, -1e-4]), "lon": base_lon + np.array([0, 1e-4, 0])})
    cercas = cercas_de_base(paradas)
    assert cercas.crs.to_epsg() == 31983 and cercas.geometry.iloc[0].area > 5e4    # buffer de 150 m

    def saida(hora_local, parado_min=30):
        # estacionado na base (com um salto de GPS para fora no meio) e depois sai para o norte
        n_par = parado_min * 6
        lat = np.r_[np.full(n_par, base_lat), base_lat + np.linspace(0, 0.01, 30)]
        lat[n_par // 2] += 0.01
        ts = pd.date_range(f"2026-11-10 {hora_local + 3:02d}:00", periods=len(lat), freq="10s", tz="UTC")
        return pd.DataFrame({"veiculo_id": "V1", "t": segundos_epoca(pd.Series(ts)), "ts": ts,
                             "lat_suave": lat, "lon_suave": base_lon})
    assert len(alertas_de_cerca(saida(2), cercas)) == 1          # o salto de GPS não conta como saída
    assert len(alertas_de_cerca(saida(10), cercas)) == 0
    assert len(alertas_de_cerca(saida(2, parado_min=1), cercas)) == 0   # só passou pela base


@pytest.fixture
def fonte_com_dados(tmp_path, monkeypatch):
    import telemetria.fonte_api as fonte
    pasta = tmp_path / "fonte"
    pasta.mkdir()
    for d in ["2026-11-03", "2026-11-04", "2026-11-05"]:
        pd.DataFrame({"placa": "ABC1D23", "motorista_id": "M001", "ts": [f"{d}T12:00:{s:02d}Z" for s in range(0, 60, 2)],
                      "lat": -23.6, "lon": -46.6, "velocidade_kmh": 30.0, "direcao": 0.0, "hdop": 1.0,
                      "satelites": 10, "ignicao": 1}).to_csv(pasta / f"telemetria_{d}.csv.gz", index=False)
    monkeypatch.setattr(fonte, "PASTA_FONTE", pasta)
    fonte._dia.cache_clear()
    return fonte, pasta


def test_extracao_com_falhas_e_watermark(fonte_com_dados, tmp_path):
    from fastapi.testclient import TestClient
    from telemetria import extracao
    fonte, pasta = fonte_com_dados
    fonte.configurar_falhas(pct_503=0.3, pct_429=0.2, seed=3)
    raw, estado = tmp_path / "raw", tmp_path / "estado.json"
    with TestClient(fonte.app, headers={"Authorization": f"Bearer {fonte.TOKEN}"}) as c:
        r1 = extracao.extrair(c, destino=raw, estado_arq=estado, dormir=lambda s: None)
        r2 = extracao.extrair(c, destino=raw, estado_arq=estado, dormir=lambda s: None)
    fonte.configurar_falhas(0, 0)
    assert r1["retries"] > 0                                    # houve falha e o retry resolveu
    assert len(r1["dias_baixados"]) == 3 and r1["watermark"] == "2026-11-04"
    assert r2["dias_baixados"] == ["2026-11-05"]               # só o último dia é rebaixado
    for d in ["2026-11-03", "2026-11-05"]:
        a = pd.read_csv(pasta / f"telemetria_{d}.csv.gz", dtype=str)
        b = pd.read_csv(raw / f"telemetria_{d}.csv.gz", dtype=str)
        pd.testing.assert_frame_equal(a, b)
    with TestClient(fonte.app) as c:                            # sem token: 401, sem retry
        with pytest.raises(extracao.ErroDeExtracao):
            extracao.extrair(c, destino=raw, estado_arq=tmp_path / "x.json", dormir=lambda s: None)


def test_ingestao_incremental_idempotente(fonte_com_dados, tmp_path):
    from telemetria import ingestao
    _, pasta = fonte_com_dados
    bronze = tmp_path / "lake" / "bronze"
    r = ingestao.ingerir(pasta, bronze)
    n = len(ingestao.ler_bronze(bronze))
    assert ingestao.ingerir(pasta, bronze, incremental=True)["arquivos"] == 0          # nada novo
    df = pd.read_csv(pasta / "telemetria_2026-11-04.csv.gz")
    df.loc[0, "velocidade_kmh"] = 99.0                                                  # dado corrigido
    df.to_csv(pasta / "telemetria_2026-11-04.csv.gz", index=False)
    r2 = ingestao.ingerir(pasta, bronze, incremental=True)
    # o arquivo UTC de 04/11 tem linhas dos dias locais 03/11 (até 3h UTC) e 04/11: só esses mudam
    assert set(r2["particoes_regravadas"]) <= {"2026-11-03", "2026-11-04"} and r2["arquivos"] < r["arquivos"] + 1
    assert "2026-11-05" not in r2["particoes_regravadas"]
    b = ingestao.ler_bronze(bronze)
    assert len(b) == n == r["linhas_bronze"] and (b["velocidade_kmh"] == 99.0).sum() == 1


def test_cliente_osrm_com_resposta_gravada():
    from telemetria.osrm import casar_trajeto
    resposta = {"code": "Ok", "tracepoints": [
        {"location": [-46.6001, -23.6001], "name": "Avenida Nazaré", "distance": 3.2, "matchings_index": 0},
        None,
        {"location": [-46.6003, -23.6004], "name": "Avenida Nazaré", "distance": 1.1, "matchings_index": 0}]}

    def responder(req):
        assert req.url.path.startswith("/match/v1/driving/") and "timestamps" in req.url.params
        return httpx.Response(200, json=resposta)
    c = httpx.Client(base_url="http://osrm", transport=httpx.MockTransport(responder))
    v = pd.DataFrame({"lat": [-23.6, -23.6002, -23.6004], "lon": [-46.6, -46.6002, -46.6003], "t": [0, 2, 4]})
    out = casar_trajeto(v, cliente=c)
    assert out["casado"].tolist() == [True, False, True] and out.loc[0, "via"] == "Avenida Nazaré"


def test_cliente_valhalla_com_resposta_gravada():
    """trace_attributes: limite da aresta quando o OSM tem; senão o padrão da classe de via."""
    from telemetria.osm import LIMITE_PADRAO
    from telemetria.valhalla import casar_trajeto
    resposta = {
        "edges": [{"names": ["Avenida Nazaré"], "speed_limit": 50, "road_class": "secondary", "way_id": 101},
                  {"names": ["Rua Bom Pastor"], "road_class": "residential", "way_id": 202}],
        "matched_points": [
            {"lat": -23.6001, "lon": -46.6001, "type": "matched", "edge_index": 0, "distance_from_trace_point": 3.2},
            {"lat": -23.6002, "lon": -46.6002, "type": "unmatched"},
            {"lat": -23.6004, "lon": -46.6003, "type": "matched", "edge_index": 1, "distance_from_trace_point": 1.1}]}
    enviados = []

    def responder(req):
        assert req.method == "POST" and req.url.path == "/trace_attributes"
        enviados.append(json.loads(req.content))
        return httpx.Response(200, json=resposta)
    c = httpx.Client(base_url="http://valhalla", transport=httpx.MockTransport(responder))
    v = pd.DataFrame({"lat": [-23.6, -23.6002, -23.6004], "lon": [-46.6, -46.6002, -46.6003], "t": [0, 2, 4]})
    out = casar_trajeto(v, cliente=c)

    corpo = enviados[0]
    assert len(corpo["shape"]) == 3 and corpo["costing"] == "auto" and corpo["shape"][2]["time"] == 4
    assert out["casado"].tolist() == [True, False, True]
    assert out.loc[0, "via"] == "Avenida Nazaré" and out.loc[0, "limite_kmh"] == 50
    assert out.loc[0, "limite_origem"] == "valhalla"
    assert out.loc[2, "limite_kmh"] == LIMITE_PADRAO["residential"]
    assert out.loc[2, "limite_origem"] == "padrao_classe"


def test_cliente_valhalla_erro_vira_runtime_error():
    from telemetria.valhalla import casar_trajeto
    erro = {"error_code": 171, "error": "No suitable edges near location", "status_code": 400,
            "status": "Bad Request"}
    c = httpx.Client(base_url="http://valhalla",
                     transport=httpx.MockTransport(lambda req: httpx.Response(400, json=erro)))
    v = pd.DataFrame({"lat": [-23.6, -23.6002], "lon": [-46.6, -46.6002], "t": [0, 2]})
    with pytest.raises(RuntimeError, match="171"):
        casar_trajeto(v, cliente=c)


@pytest.mark.skipif(importlib.util.find_spec("chdb") is None, reason="chdb não instalado")
def test_schema_clickhouse_valido():
    """O DDL roda no ClickHouse embarcado e a materialized view agrega ao inserir."""
    from chdb import session as chs
    from telemetria.clickhouse_carga import DIR_SQL, _comandos
    s = chs.Session()
    try:
        for c in _comandos(DIR_SQL / "schema.sql"):
            s.query(c)
        s.query("INSERT INTO telemetria.pontos (veiculo_id, motorista_id, ts, lat, lon, velocidade_kmh, direcao, "
                "hdop, ignicao) VALUES ('V1','D1','2026-11-03 12:00:00',-23.6,-46.6,40,0,1,1), "
                "('V2','D2','2026-11-03 12:00:02',-23.6,-46.6,50,0,1,1)")
        r = s.query("SELECT sum(pontos) AS p, uniqMerge(veiculos) AS v FROM telemetria.h3_diario", "JSON")
        dados = json.loads(str(r))["data"][0]
        assert int(dados["p"]) == 2 and int(dados["v"]) == 2
    finally:
        s.close()


def test_glm_sinistros_recupera_efeitos_e_supera_score_quando_pesos_erram():
    from telemetria import sinistros
    from telemetria.score import pontuar
    rng = np.random.default_rng(1)
    frota = pontuar(pd.DataFrame({
        "motorista_id": [f"D{i}" for i in range(15)], "km": rng.uniform(250, 500, 15),
        "freadas_100km": rng.lognormal(1.1, 0.5, 15), "arrancadas_100km": rng.lognormal(0.5, 0.5, 15),
        "pct_tempo_excesso": rng.lognormal(1.5, 0.4, 15), "pct_km_noturno": rng.lognormal(2.0, 0.4, 15),
        "pct_km_zona_risco": rng.lognormal(2.9, 0.15, 15)}))
    r, mot, decis, coef = sinistros.avaliar(frota)
    beta = coef.set_index("variavel")["beta_freq_glm"]
    assert abs(beta["freadas_100km"] - 0.30) < 0.10 and abs(beta["log_km_ano"] - 0.70) < 0.15
    assert decis["glm"].iloc[-1] > 2 * decis["glm"].iloc[0]           # decil 10 sinistra muito mais que o 1
    alt = r["cenario_verdade_diferente_dos_pesos"]["pct_do_gini_possivel"]
    assert alt["glm"] > alt["score_heuristico"] + 5                    # GLM aprende os pesos; o score não
    assert len(mot) == 15 and (mot["premio_tweedie"] > 0).all()


def test_gini_casos_conhecidos():
    from telemetria.sinistros import _gini
    sin = np.array([0, 0, 1, 3])
    exp_ = np.ones(4)
    perfeito = _gini(sin, sin, exp_)
    assert perfeito > 0 and abs(_gini(sin, -sin, exp_) + perfeito) < 1e-12   # ordem invertida: sinal oposto
    assert abs(_gini(sin, np.zeros(4), exp_)) < 1e-12                          # previsão constante: Gini 0
    # empate: a ordem das linhas dentro do grupo empatado não muda o resultado
    assert _gini([1, 0, 0, 0], [1, 1, 0, 0], exp_) == _gini([0, 1, 0, 0], [1, 1, 0, 0], exp_)


def test_carteira_respeita_faixas_e_zeros_da_frota():
    from telemetria import sinistros
    from telemetria.score import pontuar
    rng = np.random.default_rng(3)
    frota = pd.DataFrame({
        "motorista_id": [f"D{i}" for i in range(15)], "km": rng.uniform(250, 500, 15),
        "freadas_100km": rng.lognormal(1.1, 0.5, 15), "arrancadas_100km": rng.lognormal(0.5, 0.5, 15),
        "pct_tempo_excesso": np.r_[np.zeros(5), rng.uniform(1, 50, 10)],          # 1/3 de zeros
        "pct_km_noturno": np.r_[np.zeros(6), rng.uniform(1, 40, 9)],
        "pct_km_zona_risco": rng.uniform(15, 25, 15)})
    cart = sinistros.carteira_sintetica(frota, n=5000)
    for c in sinistros.PERCENTUAIS:
        assert cart[c].between(0, 100).all()
    assert abs((cart["pct_tempo_excesso"] == 0).mean() - 5 / 15) < 0.03
    r, mot, _, _ = sinistros.avaliar(pontuar(frota), n_sementes=2)
    assert np.isfinite(r["pct_do_gini_possivel"]["glm"]) and len(mot) == 15


def test_modelo_recusa_carteira_sem_sinistros():
    from telemetria import sinistros
    from telemetria.score import pontuar
    rng = np.random.default_rng(5)
    frota = pontuar(pd.DataFrame({c: rng.lognormal(1, 0.4, 15) for c in sinistros.INDICADORES}
                                 | {"motorista_id": range(15), "km": 300.0}))
    cart = sinistros.carteira_sintetica(frota, n=500).assign(n_sinistros=0, custo=0.0)
    with pytest.raises(ValueError, match="sinistro"):
        sinistros.ModeloSinistros().ajustar(cart)


def test_rota_osm_segue_as_ruas_e_marca_cruzamentos():
    """A rota do simulador sai do grafo real: cada vértice está em cima de uma via do OSM."""
    import shapely
    from telemetria.malha_osm import padrao
    m = padrao()
    cruz = m.cruzamentos()
    a, b = cruz[0], cruz[len(cruz) // 2]
    nos, xy, lim, cz = m.rota(a, b)
    assert nos[0] == a and nos[-1] == b
    assert len(lim) == len(xy) - 1 and len(cz) == len(xy)
    assert np.allclose(xy[0], m.no_xy(a)) and np.allclose(xy[-1], m.no_xy(b))
    d = shapely.distance(shapely.points(xy[:, 0], xy[:, 1])[:, None], m.geom[None, :]).min(axis=1)
    assert d.max() < 0.01                                      # vértices sobre as vias
    assert cz.sum() > 0 and not cz[0] and not cz[-1]
    assert set(np.unique(lim)) <= set(m.lim)


def test_hmm_osm_acerta_o_limite_com_ruido_de_gps():
    """Pontos com 6 m de ruído numa rota real: o HMM recupera o limite de quase todos."""
    from telemetria.malha_osm import padrao
    m = padrao()
    rng = np.random.default_rng(3)
    cruz = m.cruzamentos()
    _, xy, lim, _ = m.rota(cruz[10], cruz[-10])
    seg = np.hypot(*np.diff(xy, axis=0).T)
    cum = np.r_[0, np.cumsum(seg)]
    s = np.arange(0, cum[-1], 25.0)
    k = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    pos = xy[k] + (xy[k + 1] - xy[k]) * ((s - cum[k]) / seg[k])[:, None]
    ruido = pos + rng.normal(0, 6, pos.shape)
    lat, lon = metros_para_latlon(ruido[:, 0], ruido[:, 1], m.lat0, m.lon0)
    lim_hmm, _, _ = m.map_matching_hmm(lat, lon, np.zeros(len(s)))
    assert np.mean(lim_hmm == lim[k]) > 0.95
