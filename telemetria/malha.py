"""
Malha viária sintética em grade (ruas a cada 400 m), com três classes de via.

Laboratório: a grade tem limites conhecidos e geometria simples, o que deixa o teste unitário
do HMM legível (tests/test_extras.py). O simulador e o pipeline usam as ruas reais do Ipiranga
(malha_osm.py, grafo do OpenStreetMap), e os motores de produção são o OSRM (osrm.py) e o
Valhalla (valhalla.py) sobre o grafo completo do OSM.
"""
from dataclasses import dataclass

import numpy as np

from .config import LAT0, LON0
from .geo import latlon_para_metros

CLASSES = {"expressa": 90, "arterial": 60, "local": 40}


@dataclass(frozen=True)
class Malha:
    meia_largura: int = 15      # linhas de -15 a +15 => 31 x 31 ruas, ~12 km de lado
    espacamento_m: float = 400.0
    lat0: float = LAT0
    lon0: float = LON0

    @staticmethod
    def classe_linha(k: int) -> str:
        if k % 10 == 0:
            return "expressa"
        if k % 3 == 0:
            return "arterial"
        return "local"

    def limite_linha(self, k: int) -> int:
        return CLASSES[self.classe_linha(k)]

    def no_xy(self, i: int, j: int) -> np.ndarray:
        return np.array([i * self.espacamento_m, j * self.espacamento_m], dtype=float)

    def rota(self, a: tuple, b: tuple, rng: np.random.Generator):
        """
        Rota entre dois cruzamentos (i, j). O motorista sobe/desce até uma via rápida
        (arterial ou expressa) perto do meio do caminho, anda nela e depois desce ao destino.
        Retorna a lista de nós (de 400 em 400 m) e o limite (km/h) de cada trecho.
        """
        (i1, j1), (i2, j2) = a, b
        jm_ideal = (j1 + j2) / 2
        candidatas = [j for j in range(-self.meia_largura, self.meia_largura + 1)
                      if self.classe_linha(j) != "local"]
        jm = min(candidatas, key=lambda j: (abs(j - jm_ideal), rng.random()))
        nos = [(i1, j1)]
        limites = []

        def andar(destino, eixo):
            nonlocal nos
            i, j = nos[-1]
            alvo = destino[eixo]
            atual = (i, j)[eixo]
            passo = 1 if alvo > atual else -1
            while atual != alvo:
                atual += passo
                novo = (atual, j) if eixo == 0 else (i, atual)
                # trecho horizontal anda na linha j; trecho vertical anda na coluna i
                limites.append(self.limite_linha(j) if eixo == 0 else self.limite_linha(i))
                nos.append(novo)
                i, j = novo

        andar((i1, jm), 1)   # vertical até a via rápida
        andar((i2, jm), 0)   # horizontal pela via rápida
        andar((i2, j2), 1)   # vertical até o destino
        xy = np.array([self.no_xy(i, j) for i, j in nos])
        return nos, xy, np.array(limites, dtype=float)

    def map_matching(self, lat, lon, rumo=None):
        """
        Map matching simplificado: associa cada ponto à via mais próxima da grade.
        Se o rumo (direção do GPS) for informado, ele desempata perto de cruzamentos:
        quem anda para norte/sul está numa via vertical; leste/oeste, numa horizontal.
        Retorna (limite_kmh, classe, distancia_da_via_m).
        """
        x, y = latlon_para_metros(np.asarray(lat), np.asarray(lon), self.lat0, self.lon0)
        e = self.espacamento_m
        col = np.rint(x / e).astype(int)   # via vertical mais próxima (x = col*e)
        lin = np.rint(y / e).astype(int)   # via horizontal mais próxima (y = lin*e)
        dx = np.abs(x - col * e)
        dy = np.abs(y - lin * e)
        usa_vertical = dx <= dy
        if rumo is not None:
            r = np.radians(np.asarray(rumo, dtype=float))
            perto_cruzamento = np.abs(dx - dy) < 25.0
            norte_sul = np.abs(np.cos(r)) >= np.abs(np.sin(r))
            usa_vertical = np.where(perto_cruzamento, norte_sul, usa_vertical)
        k = np.where(usa_vertical, col, lin)
        classe = np.array([self.classe_linha(int(v)) for v in k])
        limite = np.array([CLASSES[c] for c in classe], dtype=float)
        dist = np.minimum(dx, dy)
        return limite, classe, dist

    def map_matching_hmm(self, lat, lon, grupo, rumo=None, velocidade_kmh=None,
                         sigma_m: float = 8.0, beta_m: float = 20.0, kappa_rumo: float = 2.0):
        """
        Map matching por HMM + Viterbi (Newson & Krumm, 2009), adaptado à grade.

        Estados ocultos: em que via o veículo está (a vertical ou a horizontal mais próxima).
        Emissão:   quanto mais perto o ponto está da via, mais provável (gaussiana, sigma_m).
                   Opcional: o rumo do GPS favorece a via alinhada com ele (peso kappa_rumo).
        Transição: a distância pela rua entre dois pontos consecutivos deve ser parecida
                   com a distância em linha reta (exponencial, beta_m). Trocar de via fora de
                   um cruzamento exige um "desvio" longo e fica improvável.
        O Viterbi escolhe a sequência de vias mais provável para a viagem inteira, em vez de
        decidir ponto a ponto. É isso que resolve a ambiguidade perto dos cruzamentos.
        Retorna (limite_kmh, classe, distancia_da_via_m).
        """
        x, y = latlon_para_metros(np.asarray(lat, float), np.asarray(lon, float), self.lat0, self.lon0)
        e = self.espacamento_m
        col = np.rint(x / e).astype(int)
        lin = np.rint(y / e).astype(int)
        dx = np.abs(x - col * e)           # distância até a via vertical candidata
        dy = np.abs(y - lin * e)           # distância até a via horizontal candidata
        emis = -0.5 * np.column_stack([dx, dy]) ** 2 / sigma_m ** 2
        if rumo is not None:
            r = np.radians(np.nan_to_num(np.asarray(rumo, float)))
            peso = kappa_rumo * np.ones(len(x))
            if velocidade_kmh is not None:
                peso = np.where(np.asarray(velocidade_kmh, float) > 7, peso, 0.0)   # parado, rumo não informa
            emis[:, 0] += peso * np.cos(r) ** 2
            emis[:, 1] += peso * np.sin(r) ** 2

        g = np.asarray(grupo)
        n = len(x)
        # distâncias de rota entre candidatos consecutivos (i-1 -> i), 4 combinações
        xa, ya, xb, yb = x[:-1], y[:-1], x[1:], y[1:]
        ca, la, cb, lb = col[:-1], lin[:-1], col[1:], lin[1:]
        gc = np.hypot(xb - xa, yb - ya)
        vv = np.where(ca == cb, np.abs(yb - ya), np.abs(cb - ca) * e + np.abs(ya - la * e) + np.abs(yb - la * e))
        hh = np.where(la == lb, np.abs(xb - xa), np.abs(lb - la) * e + np.abs(xa - ca * e) + np.abs(xb - ca * e))
        vh = np.abs(ya - lb * e) + np.abs(xb - ca * e)
        hv = np.abs(xa - cb * e) + np.abs(yb - la * e)
        trans = -np.abs(np.column_stack([vv, vh, hv, hh]) - gc[:, None]) / beta_m   # [V->V, V->H, H->V, H->H]

        estado = np.zeros(n, dtype=np.int8)
        novo = np.ones(n, bool)
        novo[1:] = g[1:] != g[:-1]
        ini = np.flatnonzero(novo)
        fim = np.append(ini[1:], n)
        em = emis.tolist(); tr = trans.tolist()
        for a, b in zip(ini, fim):
            s0, s1 = em[a]
            back = []
            for i in range(a + 1, b):
                t00, t01, t10, t11 = tr[i - 1]
                c0 = (s0 + t00, s1 + t10)       # chegar em V vindo de V ou de H
                c1 = (s0 + t01, s1 + t11)       # chegar em H vindo de V ou de H
                b0 = 0 if c0[0] >= c0[1] else 1
                b1 = 0 if c1[0] >= c1[1] else 1
                back.append((b0, b1))
                s0, s1 = c0[b0] + em[i][0], c1[b1] + em[i][1]
            st = 0 if s0 >= s1 else 1
            estado[b - 1] = st
            for i in range(b - 1, a, -1):
                st = back[i - a - 1][st]
                estado[i - 1] = st
        usa_vertical = estado == 0
        k = np.where(usa_vertical, col, lin)
        classe = np.array([self.classe_linha(int(v)) for v in k])
        limite = np.array([CLASSES[c] for c in classe], dtype=float)
        dist = np.where(usa_vertical, dx, dy)
        return limite, classe, dist
