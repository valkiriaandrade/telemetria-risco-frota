import numpy as np
import pandas as pd

from telemetria.limpeza import limpar, marcar_saltos


def test_salto_isolado_e_marcado(fabrica_pontos):
    lats = np.linspace(-23.60, -23.59, 20)
    lons = np.full(20, -46.60)
    lats[10] += 0.02                     # ~2 km fora, em 2 s
    df = fabrica_pontos(lats, lons)
    s = marcar_saltos(df)
    assert s[10] and s.sum() == 1


def test_trajeto_normal_nao_perde_pontos(fabrica_pontos):
    df = fabrica_pontos(np.linspace(-23.60, -23.59, 50), np.full(50, -46.60))
    assert not marcar_saltos(df).any()


def test_limpar_remove_duplicado_zero_e_hdop(fabrica_pontos):
    df = fabrica_pontos(np.linspace(-23.600, -23.598, 10), np.full(10, -46.60)).drop(columns=["t"])
    df = pd.concat([df, df.iloc[[3]]])                       # duplicado
    df.iloc[5, df.columns.get_loc("lat")] = 0.0               # (0,0)
    df.iloc[5, df.columns.get_loc("lon")] = 0.0
    df.iloc[7, df.columns.get_loc("hdop")] = 12.0            # HDOP ruim
    silver, rel, desc = limpar(df)
    motivos = set(desc["motivo_descarte"])
    assert {"duplicado", "fora_da_area", "hdop_alto"} <= motivos
    assert len(silver) == 8
    assert silver["ts"].is_monotonic_increasing
    assert {"lat_suave", "lon_suave"} <= set(silver.columns)
