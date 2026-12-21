"""
Filtro de Kalman (modelo de velocidade constante) + suavizador RTS para trajetórias de GPS.

Estado por eixo: [posição, velocidade], em metros num plano local (x leste, y norte).
    previsão:   x_k = F x_{k-1},  F = [[1, dt], [0, 1]]
                P_k = F P F' + Q,  Q = q * [[dt³/3, dt²/2], [dt²/2, dt]]   (ruído de aceleração)
    correção:   z_k = posição medida, R = (UERE * HDOP)²
O HDOP entra como incerteza da medida: ponto com geometria ruim pesa menos.
Como R e Q são iguais nos dois eixos, a covariância P é a mesma para x e y; calculamos o
ganho uma vez e aplicamos aos dois eixos.

Por que além da mediana móvel? A mediana não sabe que o carro tem inércia nem que um ponto
é menos confiável que outro. O Kalman usa as duas informações. O suavizador RTS
(Rauch-Tung-Striebel) roda de trás para frente e usa também os pontos futuros, o que é
possível porque o pipeline é em lote (batch). Em tempo real, só a passada para frente.

A trajetória é reiniciada quando o veículo muda ou quando a lacuna entre pontos passa de
`lacuna_reinicio_s` (túnel, parada com heartbeat de 60 s).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LAT0, LON0
from .geo import latlon_para_metros, metros_para_latlon

UERE_M = 2.5          # erro equivalente de distância do usuário (m); sigma ~ UERE x HDOP
SIGMA_ACEL = 1.5      # desvio-padrão da aceleração não modelada (m/s²)


def _filtrar_trecho(t, zx, zy, r, q, suavizar):
    n = len(t)
    xs = np.zeros((n, 2)); ys = np.zeros((n, 2))          # estados filtrados (x e y)
    Ps = np.zeros((n, 3))                                 # P filtrada (p00, p01, p11)
    Pp = np.zeros((n, 3))                                 # P prevista
    dts = np.zeros(n)
    x = [zx[0], 0.0]; y = [zy[0], 0.0]
    p00, p01, p11 = r[0], 0.0, 100.0                       # velocidade inicial desconhecida
    xs[0] = x; ys[0] = y; Ps[0] = (p00, p01, p11); Pp[0] = Ps[0]
    for k in range(1, n):
        dt = float(t[k] - t[k - 1]); dts[k] = dt
        # previsão
        x = [x[0] + dt * x[1], x[1]]
        y = [y[0] + dt * y[1], y[1]]
        a00 = p00 + 2 * dt * p01 + dt * dt * p11 + q * dt ** 3 / 3
        a01 = p01 + dt * p11 + q * dt * dt / 2
        a11 = p11 + q * dt
        Pp[k] = (a00, a01, a11)
        # correção (medida só de posição)
        s = a00 + r[k]
        k0, k1 = a00 / s, a01 / s
        ix, iy = zx[k] - x[0], zy[k] - y[0]
        x = [x[0] + k0 * ix, x[1] + k1 * ix]
        y = [y[0] + k0 * iy, y[1] + k1 * iy]
        p00, p01, p11 = (1 - k0) * a00, (1 - k0) * a01, a11 - k1 * a01
        xs[k] = x; ys[k] = y; Ps[k] = (p00, p01, p11)
    if not suavizar or n < 3:
        return xs[:, 0], ys[:, 0]
    # suavizador RTS (de trás para frente)
    sx, sy = xs.copy(), ys.copy()
    for k in range(n - 2, -1, -1):
        dt = dts[k + 1]
        f00, f01, f11 = Ps[k]
        b00, b01, b11 = Pp[k + 1]
        # C = P_k F' (P_{k+1|k})^-1
        m00, m01 = f00 + dt * f01, f01               # (P F')[0]
        m10, m11 = f01 + dt * f11, f11               # (P F')[1]
        det = b00 * b11 - b01 * b01
        i00, i01, i11 = b11 / det, -b01 / det, b00 / det
        c00 = m00 * i00 + m01 * i01; c01 = m00 * i01 + m01 * i11
        c10 = m10 * i00 + m11 * i01; c11 = m10 * i01 + m11 * i11
        for est, sm in ((xs, sx), (ys, sy)):
            pr0 = est[k, 0] + dt * est[k, 1]; pr1 = est[k, 1]
            d0, d1 = sm[k + 1, 0] - pr0, sm[k + 1, 1] - pr1
            sm[k, 0] = est[k, 0] + c00 * d0 + c01 * d1
            sm[k, 1] = est[k, 1] + c10 * d0 + c11 * d1
    return sx[:, 0], sy[:, 0]


def kalman_trajetorias(df: pd.DataFrame, lacuna_reinicio_s: float = 30.0, suavizar: bool = True,
                       uere_m: float = UERE_M, sigma_acel: float = SIGMA_ACEL):
    """Recebe pontos limpos (veiculo_id, t, lat, lon, hdop) e devolve (lat_kf, lon_kf) na mesma ordem."""
    ordem = np.lexsort((df["t"].to_numpy(), df["veiculo_id"].to_numpy()))
    d = df.iloc[ordem]
    zx, zy = latlon_para_metros(d["lat"].to_numpy(), d["lon"].to_numpy(), LAT0, LON0)
    t = d["t"].to_numpy().astype(float)
    r = (uere_m * d["hdop"].fillna(1.5).to_numpy()) ** 2
    veic = d["veiculo_id"].to_numpy()
    novo = np.ones(len(d), bool)
    novo[1:] = (veic[1:] != veic[:-1]) | (np.diff(t) > lacuna_reinicio_s) | (np.diff(t) <= 0)
    ini = np.flatnonzero(novo)
    fim = np.append(ini[1:], len(d))
    ox, oy = np.empty(len(d)), np.empty(len(d))
    q = sigma_acel ** 2
    for a, b in zip(ini, fim):
        ox[a:b], oy[a:b] = _filtrar_trecho(t[a:b], zx[a:b], zy[a:b], r[a:b], q, suavizar)
    lat, lon = metros_para_latlon(ox, oy, LAT0, LON0)
    out_lat, out_lon = np.empty(len(d)), np.empty(len(d))
    out_lat[ordem], out_lon[ordem] = lat, lon
    return out_lat, out_lon
