"""
Malha viária sintética em grade (ruas a cada 400 m), com três classes de via.

Por que uma grade? O ambiente do projeto não acessa o OpenStreetMap. A grade permite
simular rotas com limite de velocidade conhecido e fazer um map matching simplificado
(ponto -> via mais próxima). Em produção, essa etapa seria trocada por OSRM ou Valhalla
sobre o grafo do OSM (ver README, seção "Do protótipo à produção").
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
