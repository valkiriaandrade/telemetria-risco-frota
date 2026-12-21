import numpy as np

from telemetria.eventos import detectar_eventos
from telemetria.viagens import segmentar, stay_points


def test_stay_point_detecta_parada_longa_e_ignora_semaforo():
    # 5 min andando, 10 min parado, 1 min no semáforo, 5 min andando
    lat = np.concatenate([np.linspace(-23.60, -23.58, 150), np.full(300, -23.58),
                          np.linspace(-23.58, -23.57, 150), np.full(30, -23.57),
                          np.linspace(-23.57, -23.55, 150)])
    lon = np.full(len(lat), -46.6)
    t = np.arange(len(lat)) * 2
    paradas = stay_points(lat, lon, t)
    assert len(paradas) == 1
    a, b = paradas[0]
    assert (t[b] - t[a]) >= 590


def test_segmentar_gera_duas_viagens(fabrica_pontos):
    lat = np.concatenate([np.linspace(-23.60, -23.58, 150), np.full(300, -23.58),
                          np.linspace(-23.58, -23.56, 150)])
    vel = np.concatenate([np.full(150, 50.0), np.zeros(300), np.full(150, 50.0)])
    df = fabrica_pontos(lat, np.full(len(lat), -46.6), vel=vel)
    pontos, paradas = segmentar(df)
    assert pontos["viagem_id"].dropna().nunique() == 2
    assert len(paradas) == 1


def test_frenagem_brusca_detectada(fabrica_pontos):
    vel = np.concatenate([np.full(20, 60.0), [60, 40, 25], np.full(20, 25.0)])  # -10 km/h/s ≈ -2,8 m/s²... por 2 s
    vel[21] = 30.0      # 60 -> 30 km/h em 2 s = -4,2 m/s²
    lat = -23.6 + np.cumsum(vel / 3.6 * 2) / 111_000
    df = fabrica_pontos(lat, np.full(len(lat), -46.6), vel=vel).assign(viagem_id="V1-V0001",
                                                                        dist_m=0.0)
    _, ev = detectar_eventos(df)
    freadas = ev[ev["tipo"] == "freada_brusca"]
    assert len(freadas) == 1
    assert freadas["acel_ms2"].iloc[0] < -3.5


def _eventos_de(fabrica_pontos, vel):
    vel = np.asarray(vel, dtype=float)
    lat = -23.6 + np.cumsum(vel / 3.6 * 2) / 111_000
    df = fabrica_pontos(lat, np.full(len(lat), -46.6), vel=vel).assign(viagem_id="V1-V0001",
                                                                        dist_m=0.0)
    _, ev = detectar_eventos(df)
    return ev[ev["tipo"] == "freada_brusca"]


def test_frenagem_dividida_entre_duas_amostras(fabrica_pontos):
    # 70 -> 52 -> 34 km/h: -2,5 m/s² em cada intervalo de 2 s; nenhum passa de -3,5 sozinho
    freadas = _eventos_de(fabrica_pontos, np.concatenate([np.full(20, 70.0), [52, 34], np.full(20, 34.0)]))
    assert len(freadas) == 1


def test_frenagem_normal_prolongada_nao_e_brusca(fabrica_pontos):
    # -2,0 m/s² por 6 s (parada normal no semáforo)
    freadas = _eventos_de(fabrica_pontos, np.concatenate([np.full(20, 70.0), [55.6, 41.2, 26.8],
                                                          np.full(20, 26.8)]))
    assert freadas.empty


def test_velocidade_constante_nao_gera_evento(fabrica_pontos):
    vel = np.full(60, 38.0)
    lat = -23.6 + np.cumsum(vel / 3.6 * 2) / 111_000
    df = fabrica_pontos(lat, np.full(60, -46.6), vel=vel).assign(viagem_id="V1-V0001", dist_m=0.0)
    _, ev = detectar_eventos(df)
    assert ev.empty or not ev["tipo"].isin(["freada_brusca", "arrancada_brusca"]).any()
