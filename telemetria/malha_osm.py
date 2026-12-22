"""
Malha viária real: o grafo do OpenStreetMap do Ipiranga (osm.py) com a interface que o
simulador e o pipeline usam (rota entre cruzamentos, posição dos nós, map matching).

Coordenadas: o simulador trabalha em metros num plano local (x para leste, y para norte,
origem em LAT0/LON0, ver geo.latlon_para_metros). As vias vêm do OSM em UTM (EPSG:31983)
e são levadas para esse mesmo plano, então a ida e volta metros <-> lat/lon é exata e o
trajeto simulado cai em cima da rua desenhada no mapa.

Map matching (HMM + Viterbi, Newson & Krumm 2009):
  estados    = trechos de via candidatos perto de cada ponto (até `k` por ponto)
  emissão    = gaussiana da distância ponto -> trecho (sigma_m) + bônus se o rumo do GPS
               estiver alinhado com o trecho (kappa_rumo, só com o veículo andando)
  transição  = exp(-|distância pela rua - distância em linha reta| / beta_m)
A distância pela rua entre dois candidatos usa uma tabela de distâncias nó a nó (Dijkstra
com corte de 300 m), calculada uma vez. Tudo vetorizado com numpy, menos o laço do Viterbi.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .config import LAT0, LON0
from .geo import latlon_para_metros

CORTE_DIJKSTRA_M = 300.0     # 2 s a 100 km/h = 56 m; 300 m cobre buracos curtos de sinal
SEM_ROTA_M = 300.0           # "desvio" atribuído a pares de candidatos sem rota curta


class MalhaOSM:
    def __init__(self, vias=None, lat0: float = LAT0, lon0: float = LON0):
        import networkx as nx
        import shapely

        from . import osm

        self.lat0, self.lon0 = lat0, lon0
        vias = osm.carregar_vias() if vias is None else vias
        ll = vias.to_crs("EPSG:4326").geometry.values

        def para_local(c):
            x, y = latlon_para_metros(c[:, 1], c[:, 0], lat0, lon0)
            return np.column_stack([x, y])

        geom = shapely.transform(ll, para_local)
        lim = vias["limite_kmh"].to_numpy(float)
        u = vias["u"].astype(str).to_numpy()
        v = vias["v"].astype(str).to_numpy()
        comp = shapely.length(geom)

        # grafo não direcionado; entre dois cruzamentos fica o trecho mais rápido
        G = nx.Graph()
        for i in np.flatnonzero(comp > 0.5):
            t = comp[i] / (lim[i] / 3.6)
            if G.has_edge(u[i], v[i]) and G[u[i]][v[i]]["tempo_s"] <= t:
                continue
            G.add_edge(u[i], v[i], idx=int(i), tempo_s=float(t), comprimento_m=float(comp[i]))
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        ok = np.array([a in G and b in G for a, b in zip(u, v)]) & (comp > 0.5)
        sel = np.flatnonzero(ok)
        nova = {int(i): k for k, i in enumerate(sel)}
        for _, _, d in G.edges(data=True):
            d["idx"] = nova[d["idx"]]

        self.G = G
        self.geom = geom[sel]
        self.comp = comp[sel]
        self.lim = lim[sel]
        self.classe = vias["classe"].to_numpy()[sel]
        self.nome = vias["nome"].to_numpy()[sel] if "nome" in vias else np.full(len(sel), None)
        self.arv = shapely.STRtree(self.geom)
        self.grau = dict(G.degree())
        pos = {}
        for i in range(len(sel)):
            c = shapely.get_coordinates(self.geom[i])
            pos.setdefault(u[sel[i]], c[0])
            pos.setdefault(v[sel[i]], c[-1])
        self.pos = pos
        self.nos = list(G.nodes)
        self.no_i = {n: k for k, n in enumerate(self.nos)}
        self.u_i = np.array([self.no_i[a] for a in u[sel]])
        self.v_i = np.array([self.no_i[b] for b in v[sel]])
        xy = np.array([pos[n] for n in self.nos])
        self.xmin, self.ymin = xy.min(axis=0)
        self.xmax, self.ymax = xy.max(axis=0)
        self._dist_nos = None

    # ------------------------------------------------------------------ nós e rotas
    def no_xy(self, no) -> np.ndarray:
        return np.asarray(self.pos[no], dtype=float)

    def cruzamentos(self, margem_m: float = 400.0, grau_min: int = 3) -> list:
        """Cruzamentos (nós com 3+ vias) longe da borda do recorte."""
        out = []
        for n in self.nos:
            x, y = self.pos[n]
            if (self.grau[n] >= grau_min and self.xmin + margem_m < x < self.xmax - margem_m
                    and self.ymin + margem_m < y < self.ymax - margem_m):
                out.append(n)
        return out

    def mais_proximo(self, x: float, y: float, candidatos: list) -> object:
        xy = np.array([self.pos[n] for n in candidatos])
        return candidatos[int(np.argmin(np.hypot(xy[:, 0] - x, xy[:, 1] - y)))]

    @lru_cache(maxsize=4096)
    def _caminho(self, a, b):
        import networkx as nx
        return tuple(nx.shortest_path(self.G, a, b, weight="tempo_s"))

    def rota(self, a, b, rng=None):
        """
        Rota mais rápida entre dois nós. Retorna (nós, xy, limites, cruz):
          xy       vértices da polilinha seguindo o desenho da rua (n x 2, metros)
          limites  limite em km/h de cada segmento (n - 1)
          cruz     True nos vértices que são cruzamento (3+ vias), onde pode haver semáforo
        """
        import shapely
        nos = self._caminho(a, b)
        pts, lims, cruz = [self.no_xy(nos[0])], [], [False]
        for n1, n2 in zip(nos[:-1], nos[1:]):
            i = self.G[n1][n2]["idx"]
            c = shapely.get_coordinates(self.geom[i])
            if self.nos[self.u_i[i]] != n1:
                c = c[::-1]
            for p in c[1:]:
                if np.hypot(*(p - pts[-1])) < 0.05:
                    continue
                pts.append(p)
                lims.append(self.lim[i])
                cruz.append(False)
            cruz[-1] = self.grau[n2] >= 3 and n2 != nos[-1]
        return list(nos), np.array(pts), np.array(lims, dtype=float), np.array(cruz)

    # ------------------------------------------------------------------ map matching
    def _tabela_distancias(self):
        """Distância pela rua entre pares de nós a até CORTE_DIJKSTRA_M (chave = a * N + b)."""
        if self._dist_nos is None:
            import networkx as nx
            n = len(self.nos)
            chaves, dist = [], []
            for a, comp in nx.all_pairs_dijkstra_path_length(self.G, cutoff=CORTE_DIJKSTRA_M,
                                                              weight="comprimento_m"):
                ia = self.no_i[a]
                for b, d in comp.items():
                    chaves.append(ia * n + self.no_i[b])
                    dist.append(d)
            chaves = np.array(chaves, dtype=np.int64)
            ordem = np.argsort(chaves)
            self._dist_nos = (chaves[ordem], np.array(dist)[ordem])
        return self._dist_nos

    def _dist_rua_nos(self, a, b):
        chaves, dist = self._tabela_distancias()
        q = a.astype(np.int64) * len(self.nos) + b
        k = np.clip(np.searchsorted(chaves, q), 0, len(chaves) - 1)
        return np.where(chaves[k] == q, dist[k], np.inf)

    def _candidatos(self, x, y, k, raio_m):
        import shapely
        pts = shapely.points(x, y)
        n = len(pts)
        ip, ig = self.arv.query(pts, predicate="dwithin", distance=raio_m)
        d = shapely.distance(self.geom[ig], pts[ip])
        ordem = np.lexsort((d, ip))
        ip, ig, d = ip[ordem], ig[ordem], d[ordem]
        inicio = np.searchsorted(ip, np.arange(n))
        rank = np.arange(len(ip)) - inicio[ip]
        manter = rank < k
        cand = np.full((n, k), -1)
        dist = np.full((n, k), np.inf)
        cand[ip[manter], rank[manter]] = ig[manter]
        dist[ip[manter], rank[manter]] = d[manter]
        vazio = cand[:, 0] < 0                      # nenhum trecho no raio: fica o mais próximo
        if vazio.any():
            g = self.arv.nearest(pts[vazio])
            cand[vazio, 0] = g
            dist[vazio, 0] = shapely.distance(self.geom[g], pts[vazio])
        valido = cand >= 0
        c = np.where(valido, cand, 0)
        s = shapely.line_locate_point(self.geom[c], np.repeat(pts[:, None], k, axis=1))
        return c, np.where(valido, dist, np.inf), np.where(valido, s, 0.0), valido

    def _rumo_trecho(self, c, s):
        """Rumo (graus, 0 = norte) da rua no ponto projetado."""
        import shapely
        g = self.geom[c]
        a = shapely.get_coordinates(shapely.line_interpolate_point(g, np.maximum(s - 3, 0)).ravel())
        b = shapely.get_coordinates(shapely.line_interpolate_point(g, np.minimum(s + 3, self.comp[c])).ravel())
        return np.degrees(np.arctan2(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])).reshape(c.shape)

    def _emissao(self, c, d, s, rumo, velocidade_kmh, sigma_m, kappa_rumo):
        em = -0.5 * (d / sigma_m) ** 2
        if rumo is not None:
            r = np.nan_to_num(np.asarray(rumo, float))
            alinh = np.cos(np.radians(r[:, None] - self._rumo_trecho(c, s))) ** 2   # mão dupla
            peso = np.full(len(r), kappa_rumo)
            if velocidade_kmh is not None:
                peso = np.where(np.asarray(velocidade_kmh, float) > 7, peso, 0.0)   # parado, rumo não informa
            em = em + peso[:, None] * alinh
        return np.where(np.isfinite(d), em, -1e9)

    def _saida(self, c, escolha, d):
        e = c[np.arange(len(c)), escolha]
        return self.lim[e].astype(float), self.classe[e], d[np.arange(len(c)), escolha]

    def map_matching(self, lat, lon, rumo=None, velocidade_kmh=None, k=5, raio_m=60.0,
                     sigma_m=8.0, kappa_rumo=2.0):
        """Ponto a ponto: o trecho mais provável de cada ponto, sem olhar a viagem.
        Sem rumo, é a via mais próxima. Retorna (limite_kmh, classe, distancia_da_via_m)."""
        x, y = latlon_para_metros(np.asarray(lat, float), np.asarray(lon, float), self.lat0, self.lon0)
        c, d, s, _ = self._candidatos(x, y, k, raio_m)
        em = self._emissao(c, d, s, rumo, velocidade_kmh, sigma_m, kappa_rumo)
        return self._saida(c, np.argmax(em, axis=1), d)

    def map_matching_hmm(self, lat, lon, grupo, rumo=None, velocidade_kmh=None, k=5, raio_m=60.0,
                         sigma_m=8.0, beta_m=20.0, kappa_rumo=2.0):
        """HMM + Viterbi por viagem (`grupo`). Retorna (limite_kmh, classe, distancia_da_via_m)."""
        x, y = latlon_para_metros(np.asarray(lat, float), np.asarray(lon, float), self.lat0, self.lon0)
        n = len(x)
        c, d, s, _ = self._candidatos(x, y, k, raio_m)
        em = self._emissao(c, d, s, rumo, velocidade_kmh, sigma_m, kappa_rumo)

        # transições (i-1 -> i) para todos os pares de candidatos: (n-1, k, k)
        tr = np.zeros((max(n - 1, 0), k, k))
        gc = np.hypot(np.diff(x), np.diff(y))
        for ini in range(0, n - 1, 50_000):                 # em blocos, para caber na memória
            fim = min(ini + 50_000, n - 1)
            ca, sa = c[ini:fim, :, None], s[ini:fim, :, None]
            cb, sb = c[ini + 1:fim + 1, None, :], s[ini + 1:fim + 1, None, :]
            ca, cb = np.broadcast_arrays(ca, cb)
            sa, sb = np.broadcast_arrays(sa, sb)
            rota = np.where(ca == cb, np.abs(sb - sa), np.inf)
            for na, da in ((self.u_i[ca], sa), (self.v_i[ca], self.comp[ca] - sa)):
                for nb, db in ((self.u_i[cb], sb), (self.v_i[cb], self.comp[cb] - sb)):
                    rota = np.minimum(rota, da + self._dist_rua_nos(na, nb) + db)
            g = gc[ini:fim, None, None]
            rota = np.where(np.isfinite(rota), rota, g + SEM_ROTA_M)
            tr[ini:fim] = -np.abs(rota - g) / beta_m

        escolha = np.zeros(n, dtype=int)
        gr = np.asarray(grupo)
        novo = np.ones(n, bool)
        novo[1:] = gr[1:] != gr[:-1]
        ini = np.flatnonzero(novo)
        fim = np.append(ini[1:], n)
        for a, b in zip(ini, fim):
            score = em[a].copy()
            volta = np.zeros((b - a, k), dtype=int)
            for i in range(a + 1, b):
                tot = score[:, None] + tr[i - 1]
                arg = tot.argmax(axis=0)
                score = tot[arg, np.arange(k)] + em[i]
                volta[i - a] = arg
            j = int(score.argmax())
            escolha[b - 1] = j
            for i in range(b - 1, a, -1):
                j = int(volta[i - a][j])
                escolha[i - 1] = j
        return self._saida(c, escolha, d)


@lru_cache(maxsize=1)
def padrao() -> MalhaOSM:
    """Instância única (carregar as vias e montar o grafo leva alguns segundos)."""
    return MalhaOSM()
