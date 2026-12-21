import numpy as np
import pandas as pd

from telemetria.lgpd import pseudonimizar
from telemetria.score import _encolher
from telemetria.seguranca import alertas


def test_pseudonimo_estavel_e_nao_revela_placa():
    a, b = pseudonimizar("ABC1D23", "V"), pseudonimizar("ABC1D23", "V")
    assert a == b and "ABC" not in a and a.startswith("V")
    assert pseudonimizar("XYZ9Z99", "V") != a


def test_encolhimento_puxa_pouca_exposicao_para_a_media():
    eventos = pd.Series([1, 50])
    km = pd.Series([1.0, 1000.0])          # 1 evento em 1 km = 100/100 km "bruto"
    taxa = _encolher(eventos, km, k=100)
    assert taxa.iloc[0] < 50               # muito menor que a taxa bruta de 100
    assert abs(taxa.iloc[1] - 5.0) < 0.5   # quem tem muita exposição quase não muda


def test_alerta_reboque(fabrica_pontos):
    lat = np.concatenate([np.full(30, -23.60), np.linspace(-23.60, -23.58, 60)])
    vel = np.concatenate([np.zeros(30), np.full(60, 40.0)])
    ign = np.zeros(90, int)
    df = fabrica_pontos(lat, np.full(90, -46.6), vel=vel, ign=ign, t0=1_700_020_000)
    a = alertas(df)
    assert (a["tipo"] == "movimento_sem_ignicao").any()


def test_alerta_silencio_e_reaparecimento(fabrica_pontos):
    df = fabrica_pontos(np.linspace(-23.60, -23.599, 10), np.full(10, -46.6))
    depois = fabrica_pontos(np.linspace(-23.55, -23.549, 10), np.full(10, -46.6),
                            t0=int(df["t"].max()) + 900)
    a = alertas(pd.concat([df, depois], ignore_index=True))
    assert {"silencio_em_movimento", "reaparecimento_distante"} <= set(a["tipo"])


def test_parado_com_ignicao_desligada_nao_alerta(fabrica_pontos):
    df = fabrica_pontos(np.full(60, -23.6) + np.random.default_rng(0).normal(0, 3e-5, 60),
                        np.full(60, -46.6), vel=np.zeros(60), ign=np.zeros(60, int))
    assert alertas(df).empty


def test_dbscan_acha_aglomerado_e_ignora_isolados():
    from telemetria.agrupamentos import agrupar_eventos, resumo_clusters
    rng = np.random.default_rng(1)
    perto = pd.DataFrame({"lat": -23.6 + rng.normal(0, 0.0003, 30), "lon": -46.6 + rng.normal(0, 0.0003, 30)})
    longe = pd.DataFrame({"lat": -23.6 + rng.uniform(-0.05, 0.05, 15), "lon": -46.6 + rng.uniform(-0.05, 0.05, 15)})
    ev = pd.concat([perto, longe], ignore_index=True).assign(
        tipo="freada_brusca", veiculo_id="V1", velocidade_kmh=40.0)
    e = agrupar_eventos(ev, "dbscan")
    assert e["cluster"].iloc[:30].eq(0).mean() > 0.9
    assert (e["cluster"].iloc[30:] == -1).mean() > 0.8
    r = resumo_clusters(e)
    assert len(r) == 1 and r["raio_p90_m"].iloc[0] < 120
