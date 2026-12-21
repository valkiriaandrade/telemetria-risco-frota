import numpy as np

from telemetria.geo import haversine_m, latlon_para_metros, metros_para_latlon, rumo_graus


def test_haversine_distancia_conhecida():
    # Praça da Sé -> Av. Paulista/MASP: ~2,9 km em linha reta
    d = haversine_m(-23.5505, -46.6340, -23.5614, -46.6559)
    assert 2500 < d < 3000


def test_haversine_zero_e_simetria():
    assert haversine_m(-23.5, -46.6, -23.5, -46.6) == 0
    a = haversine_m(-23.5, -46.6, -23.6, -46.7)
    b = haversine_m(-23.6, -46.7, -23.5, -46.6)
    assert np.isclose(a, b)


def test_rumo_norte_e_leste():
    assert np.isclose(rumo_graus(-23.6, -46.6, -23.5, -46.6), 0, atol=0.1)
    assert np.isclose(rumo_graus(-23.6, -46.6, -23.6, -46.5), 90, atol=0.1)


def test_ida_e_volta_plano_local():
    lat, lon = metros_para_latlon(np.array([1000.0]), np.array([-500.0]), -23.5, -46.6)
    x, y = latlon_para_metros(lat, lon, -23.5, -46.6)
    assert np.allclose([x[0], y[0]], [1000, -500], atol=0.01)
