"""
Ruas reais do OpenStreetMap (OSM) e map matching HMM sobre o grafo viário.

Fonte dos dados (duas opções, mesmo conteúdo OSM):
  1. Overture Maps (padrão): o tema "transportation" da Overture é derivado do OSM e fica em
     GeoParquet público no S3. Lemos só os row groups cuja bbox cruza a área (filtro pelas
     estatísticas do Parquet), então baixamos poucos MB em vez do planeta inteiro.
  2. osmnx (Overpass API): `baixar_osmnx()`, para quem tem acesso direto à API do OSM.
Dados © colaboradores do OpenStreetMap, licença ODbL; distribuídos pela Overture Maps Foundation.

O que este módulo faz:
  * monta as vias dirigíveis como GeoDataFrame (GeoPandas + Shapely) em SIRGAS 2000 / UTM 23S
    (EPSG:31983), com limite de velocidade do OSM (tag maxspeed) ou padrão do CTB por classe;
  * monta o grafo viário (networkx), quebrando cada via nos seus conectores (cruzamentos);
  * simula viagens reais no Ipiranga (rota mais rápida no grafo) com ruído de GPS e gabarito;
  * compara map matching "via mais próxima" x HMM + Viterbi (Newson & Krumm, 2009).
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DADOS

log = logging.getLogger(__name__)

CRS_METRICO = "EPSG:31983"   # SIRGAS 2000 / UTM zona 23S (São Paulo)
BBOX_IPIRANGA = (-46.64, -23.62, -46.58, -23.565)   # (lon_min, lat_min, lon_max, lat_max)
RELEASE_OVERTURE = "2026-12-16.0"
ARQ_VIAS = DADOS / "osm" / "ipiranga_vias.parquet"

# limite padrão quando a via não tem maxspeed no OSM (CTB art. 61 + prática de SP)
LIMITE_PADRAO = {"motorway": 90, "trunk": 70, "primary": 60, "secondary": 50, "tertiary": 40,
                 "unclassified": 30, "residential": 30, "living_street": 20, "service": 20}


# ----------------------------------------------------------------------------- download
def baixar_overture(bbox=BBOX_IPIRANGA, release=RELEASE_OVERTURE, destino: Path = ARQ_VIAS) -> Path:
    """Baixa os segmentos de via da Overture (derivados do OSM) que cruzam a bbox."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import s3fs

    fs = s3fs.S3FileSystem(anon=True, client_kwargs={"region_name": "us-west-2"})
    base = f"overturemaps-us-west-2/release/{release}/theme=transportation/type=segment/"
    x0, y0, x1, y1 = bbox
    colunas = ["id", "geometry", "bbox", "subtype", "class", "names", "speed_limits", "sources", "connectors"]
    tabelas = []
    for arq in sorted(fs.ls(base)):
        pf = pq.ParquetFile(arq, filesystem=fs)
        md = pf.metadata
        nomes = [md.schema.column(i).path for i in range(md.num_columns)]
        ix = {k: nomes.index(f"bbox.{k}") for k in ("xmin", "xmax", "ymin", "ymax")}
        rgs = []
        for r in range(md.num_row_groups):
            st = {k: md.row_group(r).column(i).statistics for k, i in ix.items()}
            if st["xmin"].min <= x1 and st["xmax"].max >= x0 and st["ymin"].min <= y1 and st["ymax"].max >= y0:
                rgs.append(r)
        if rgs:
            tabelas.append(pf.read_row_groups(rgs, columns=colunas))
    t = pa.concat_tables(tabelas)
    b = t["bbox"]
    filtro = pc.and_(
        pc.and_(pc.greater_equal(pc.struct_field(b, "xmax"), x0), pc.less_equal(pc.struct_field(b, "xmin"), x1)),
        pc.and_(pc.greater_equal(pc.struct_field(b, "ymax"), y0), pc.less_equal(pc.struct_field(b, "ymin"), y1)))
    t = t.filter(pc.and_(filtro, pc.equal(t["subtype"], "road")))
    destino.parent.mkdir(parents=True, exist_ok=True)
    gdf = _de_overture(t.to_pandas())
    gdf.to_parquet(destino, index=False)
    log.info("OSM/Overture: %d trechos de via salvos em %s", len(gdf), destino)
    return destino


def baixar_osmnx(bbox=BBOX_IPIRANGA, destino: Path = ARQ_VIAS) -> Path:
    """Alternativa: baixa direto do OSM pela Overpass API com osmnx (precisa de internet aberta)."""
    import osmnx as ox
    G = ox.graph_from_bbox(bbox, network_type="drive", simplify=True)
    arestas = ox.graph_to_gdfs(G, nodes=False).reset_index()

    def _limite(v):
        v = v[0] if isinstance(v, list) else v
        try:
            return float(str(v).split()[0])
        except (TypeError, ValueError):
            return np.nan
    classe = arestas["highway"].map(lambda h: h[0] if isinstance(h, list) else h)
    gdf = arestas.assign(
        id=arestas["osmid"].astype(str) + "_" + arestas["key"].astype(str),
        osm_way=arestas["osmid"].map(lambda o: f"w{o[0] if isinstance(o, list) else o}"),
        classe=classe, nome=arestas.get("name"),
        limite_osm=arestas.get("maxspeed", pd.Series(np.nan, index=arestas.index)).map(_limite),
        u=arestas["u"].astype(str), v=arestas["v"].astype(str))
    gdf = gdf[["id", "osm_way", "classe", "nome", "limite_osm", "u", "v", "geometry"]]
    gdf = _limites(gdf[gdf["classe"].isin(LIMITE_PADRAO)])
    destino.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_crs(CRS_METRICO).to_parquet(destino, index=False)
    return destino


# ----------------------------------------------------------------------------- vias e grafo
def _limites(gdf):
    gdf = gdf.copy()
    gdf["limite_fonte"] = np.where(gdf["limite_osm"].notna(), "osm_maxspeed", "padrao_ctb")
    gdf["limite_kmh"] = gdf["limite_osm"].fillna(gdf["classe"].map(LIMITE_PADRAO)).astype(float)
    return gdf


def _de_overture(df: pd.DataFrame):
    """Segmentos Overture -> trechos entre conectores (arestas do grafo), em EPSG:31983."""
    import geopandas as gpd
    from shapely import wkb
    from shapely.ops import substring

    df = df[df["class"].isin(LIMITE_PADRAO)].reset_index(drop=True)
    geom = gpd.GeoSeries([wkb.loads(bytes(g)) for g in df["geometry"]], crs="EPSG:4326").to_crs(CRS_METRICO)

    def _vel(sl):
        if sl is None or len(sl) == 0:
            return np.nan
        for s in sl:
            mx = s.get("max_speed") if isinstance(s, dict) else None
            if mx and s.get("when") is None and s.get("between") is None:
                return float(mx["value"]) * (1.609 if mx.get("unit") == "mph" else 1.0)
        return np.nan

    linhas = []
    for i, r in df.iterrows():
        g = geom.iloc[i]
        cons = sorted(((float(c["at"]), c["connector_id"]) for c in (r["connectors"] if r["connectors"] is not None else [])),
                      key=lambda c: c[0])
        if len(cons) < 2:
            continue
        fonte = r["sources"][0] if r["sources"] is not None and len(r["sources"]) else {}
        nome = r["names"]["primary"] if isinstance(r["names"], dict) else None
        lim = _vel(r["speed_limits"])
        for (a, ca), (b, cb) in zip(cons[:-1], cons[1:]):
            if b - a <= 1e-9:
                continue
            parte = substring(g, a, b, normalized=True)
            if parte.length < 0.5:
                continue
            linhas.append({"id": f"{r['id']}@{a:.4f}", "osm_way": (fonte.get("record_id") or "").split("@")[0],
                           "classe": r["class"], "nome": nome, "limite_osm": lim, "u": ca, "v": cb,
                           "geometry": parte})
    gdf = gpd.GeoDataFrame(linhas, geometry="geometry", crs=CRS_METRICO)
    return _limites(gdf)


def carregar_vias(caminho: Path = ARQ_VIAS):
    import geopandas as gpd
    if not Path(caminho).exists():
        baixar_overture(destino=Path(caminho))
    gdf = gpd.read_parquet(caminho)
    gdf["comprimento_m"] = gdf.geometry.length
    return gdf.reset_index(drop=True)


def montar_grafo(vias):
    """Grafo não direcionado: nós = cruzamentos (conectores), arestas = trechos de via."""
    import networkx as nx
    G = nx.Graph()
    for i, r in vias.iterrows():
        tempo = r["comprimento_m"] / (r["limite_kmh"] / 3.6)
        if G.has_edge(r["u"], r["v"]) and G[r["u"]][r["v"]]["tempo_s"] <= tempo:
            continue
        G.add_edge(r["u"], r["v"], idx=i, comprimento_m=r["comprimento_m"], tempo_s=tempo)
    # fica só com o maior componente conectado (vias soltas na borda do recorte não servem para rota)
    maior = max(nx.connected_components(G), key=len)
    return G.subgraph(maior).copy()


# ----------------------------------------------------------------------------- simulação
def simular_viagens(vias, G, n_viagens=40, sigma_gps_m=5.0, intervalo_s=2, seed=7, dist_min_m=1500):
    """Viagens pela rota mais rápida entre cruzamentos sorteados. Retorna pontos com gabarito."""
    import networkx as nx
    from shapely.geometry import Point
    from shapely.ops import linemerge  # noqa: F401  (mantido para quem quiser juntar geometrias)

    rng = np.random.default_rng(seed)
    nos = list(G.nodes)
    pos = {}
    for u, v, d in G.edges(data=True):
        g = vias.geometry.iloc[d["idx"]]
        pos.setdefault(vias.at[d["idx"], "u"], g.coords[0])
        pos.setdefault(vias.at[d["idx"], "v"], g.coords[-1])
    linhas, vid = [], 0
    while vid < n_viagens:
        a, b = rng.choice(len(nos), 2, replace=False)
        a, b = nos[a], nos[b]
        if np.hypot(*(np.subtract(pos[a], pos[b]))) < dist_min_m:
            continue
        try:
            caminho = nx.shortest_path(G, a, b, weight="tempo_s")
        except nx.NetworkXNoPath:
            continue
        vid += 1
        # percorre aresta por aresta, a uma velocidade de 70-100% do limite
        t, sobra = 0.0, 0.0
        for u, v in zip(caminho[:-1], caminho[1:]):
            idx = G[u][v]["idx"]
            geo = vias.geometry.iloc[idx]
            if vias.at[idx, "u"] != u:
                geo = type(geo)(list(geo.coords)[::-1])
            vel = vias.at[idx, "limite_kmh"] / 3.6 * rng.uniform(0.7, 1.0)
            s = sobra * vel
            while s <= geo.length:
                p = geo.interpolate(s)
                linhas.append((vid, t, p.x, p.y, idx, vias.at[idx, "limite_kmh"]))
                s += vel * intervalo_s
                t += intervalo_s
            sobra = (s - geo.length) / vel
    df = pd.DataFrame(linhas, columns=["viagem", "t", "x_verd", "y_verd", "aresta_verd", "limite_verd"])
    df["x"] = df["x_verd"] + rng.normal(0, sigma_gps_m, len(df))
    df["y"] = df["y_verd"] + rng.normal(0, sigma_gps_m, len(df))
    return df


# ----------------------------------------------------------------------------- map matching
def map_matching_proximo(vias, x, y):
    """Baseline: cada ponto vai para o trecho de via mais próximo (STRtree do Shapely)."""
    import shapely
    arv = shapely.STRtree(vias.geometry.values)
    idx = arv.nearest(shapely.points(x, y))
    return np.asarray(idx)


def map_matching_hmm(vias, G, pontos, raio_m=50.0, sigma_m=5.0, beta_m=5.0, max_candidatos=8):
    """
    HMM + Viterbi no grafo real (Newson & Krumm, 2009).
      emissão:   gaussiana da distância ponto -> trecho (sigma_m)
      transição: exp(-|distância pela rua - distância em linha reta| / beta_m)
    A distância pela rua sai do Dijkstra no grafo (com cache por nó).
    """
    import networkx as nx
    import shapely

    arv = shapely.STRtree(vias.geometry.values)
    geoms = vias.geometry.values
    comp = vias["comprimento_m"].to_numpy()
    u_arr, v_arr = vias["u"].to_numpy(), vias["v"].to_numpy()
    no_ok = set(G.nodes)

    @lru_cache(maxsize=20000)
    def dij(no):
        if no not in no_ok:
            return {}
        return nx.single_source_dijkstra_path_length(G, no, cutoff=3000, weight="comprimento_m")

    def rota(ca, sa, cb, sb):
        if ca == cb:
            return abs(sb - sa)
        melhor = np.inf
        for na, da in ((u_arr[ca], sa), (v_arr[ca], comp[ca] - sa)):
            d = dij(na)
            for nb, db in ((u_arr[cb], sb), (v_arr[cb], comp[cb] - sb)):
                if nb in d:
                    melhor = min(melhor, da + d[nb] + db)
        return melhor

    saida = np.full(len(pontos), -1)
    for _, grp in pontos.groupby("viagem", sort=False):
        idxs = grp.index.to_numpy()
        pts = shapely.points(grp["x"].to_numpy(), grp["y"].to_numpy())
        cands = []
        for p in pts:
            c = arv.query(p, predicate="dwithin", distance=raio_m)
            if len(c) == 0:
                c = np.array([arv.nearest(p)])
            d = shapely.distance(geoms[c], p)
            ordem = np.argsort(d)[:max_candidatos]
            c, d = c[ordem], d[ordem]
            s = shapely.line_locate_point(geoms[c], p)
            cands.append((c, d, s))
        # Viterbi
        c0, d0, _ = cands[0]
        score = -0.5 * (d0 / sigma_m) ** 2
        voltas = []
        for k in range(1, len(pts)):
            ca, _, sa = cands[k - 1]
            cb, db, sb = cands[k]
            gc = shapely.distance(pts[k - 1], pts[k])
            tr = np.array([[-abs(rota(ca[i], sa[i], cb[j], sb[j]) - gc) / beta_m for j in range(len(cb))]
                           for i in range(len(ca))])
            tot = score[:, None] + tr
            arg = np.argmax(tot, axis=0)
            score = tot[arg, np.arange(len(cb))] - 0.5 * (db / sigma_m) ** 2
            if not np.isfinite(score).any():           # quebra (sem rota possível): reinicia
                score = -0.5 * (db / sigma_m) ** 2
            voltas.append(arg)
        j = int(np.argmax(score))
        escolha = [cands[-1][0][j]]
        for k in range(len(pts) - 1, 0, -1):
            j = int(voltas[k - 1][j])
            escolha.append(cands[k - 1][0][j])
        saida[idxs] = escolha[::-1]
    return saida


def avaliar(n_viagens=40, sigmas=(5.0, 15.0), seed=7, salvar: Path | None = None) -> dict:
    """Mede % de pontos no trecho certo e com o limite certo, para cada nível de ruído."""
    vias = carregar_vias()
    G = montar_grafo(vias)
    res = {"trechos_de_via": int(len(vias)), "cruzamentos_no_grafo": G.number_of_nodes(),
           "pct_limite_do_osm": round(100 * float((vias["limite_fonte"] == "osm_maxspeed").mean()), 1),
           "ruido": {}}
    for sigma in sigmas:
        pts = simular_viagens(vias, G, n_viagens=n_viagens, sigma_gps_m=sigma, seed=seed)
        prox = map_matching_proximo(vias, pts["x"].to_numpy(), pts["y"].to_numpy())
        hmm = map_matching_hmm(vias, G, pts, sigma_m=max(sigma, 5.0), raio_m=max(50.0, 4 * sigma))
        import shapely
        lim = vias["limite_kmh"].to_numpy()
        way = vias["osm_way"].to_numpy()
        verd = shapely.points(pts["x_verd"].to_numpy(), pts["y_verd"].to_numpy())
        r = {}
        for nome, m in (("via_mais_proxima", prox), ("hmm_viterbi", hmm)):
            # "na via certa": o trecho escolhido passa a menos de 2 m da posição verdadeira
            # (num cruzamento, o trecho vizinho também está certo do ponto de vista físico)
            perto = shapely.distance(vias.geometry.values[m], verd) < 2.0
            r[nome] = {"pct_trecho_certo": round(100 * float(np.mean(m == pts["aresta_verd"])), 1),
                       "pct_na_via_certa_2m": round(100 * float(np.mean(perto)), 1),
                       "pct_via_osm_certa": round(100 * float(np.mean(way[m] == way[pts["aresta_verd"]])), 1),
                       "pct_limite_certo": round(100 * float(np.mean(lim[m] == pts["limite_verd"])), 1)}
        res["ruido"][f"sigma_{int(sigma)}m"] = {"pontos": int(len(pts)), **r}
        if salvar is not None and sigma == sigmas[-1]:
            pts.assign(m_proximo=prox, m_hmm=hmm).to_parquet(salvar, index=False)
    return res


def figura_map_matching(vias, pts, destino: Path, viagem=None):
    """Mapa de uma viagem no Ipiranga: ruas do OSM, GPS com ruído e o que cada método escolheu."""
    import shapely

    from .mapas import plt   # backend Agg e fontes das figuras do relatório

    if viagem is None:   # a viagem em que o HMM mais ganha da via mais próxima
        ganho = pts.assign(g=(pts["m_hmm"] == pts["aresta_verd"]).astype(int)
                           - (pts["m_proximo"] == pts["aresta_verd"]).astype(int))
        viagem = ganho.groupby("viagem")["g"].sum().idxmax()
    v = pts[pts["viagem"] == viagem]
    x0, x1 = v["x"].min() - 250, v["x"].max() + 250
    y0, y1 = v["y"].min() - 250, v["y"].max() + 250
    recorte = vias.cx[x0:x1, y0:y1]
    # "compressed": encosta os dois mapas (proporção fixa) e reserva espaço para títulos e crédito
    fig, eixos = plt.subplots(1, 2, figsize=(12, 6.4), sharex=True, sharey=True, layout="compressed")
    verd = shapely.points(v["x_verd"].to_numpy(), v["y_verd"].to_numpy())
    for ax, col, titulo in ((eixos[0], "m_proximo", "Via mais próxima"), (eixos[1], "m_hmm", "HMM + Viterbi")):
        recorte.plot(ax=ax, color="#c9c9c9", linewidth=0.6)
        recorte[recorte["classe"].isin(["trunk", "primary", "secondary"])].plot(ax=ax, color="#9a9a9a", linewidth=1.4)
        vias.iloc[v["aresta_verd"].unique()].plot(ax=ax, color="#1f77b4", linewidth=3, alpha=0.35)
        certo = shapely.distance(vias.geometry.values[v[col].to_numpy()], verd) < 2.0
        ax.scatter(v["x"], v["y"], s=6, color="#555555", label="GPS com ruído", zorder=3)
        ax.scatter(v.loc[~certo, "x"], v.loc[~certo, "y"], s=22, color="#d62728", zorder=4,
                   label=f"associado à\nvia errada ({(~certo).sum()})")
        ax.set_title(f"{titulo}\n{100 * certo.mean():.0f}% dos pontos na via certa", y=1.0)  # y fixo: alinha os dois
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.set_axis_off()
        ax.legend(loc="upper left", framealpha=0.9)   # canto livre do trajeto
    fig.suptitle("Map matching nas ruas reais do Ipiranga (OpenStreetMap),\nGPS com erro de 15 m "
                 "(cânion urbano). Azul = rota verdadeira")
    fig.supxlabel("Dados © colaboradores do OpenStreetMap (ODbL), via Overture Maps", fontsize="small",
                  color="#666666")
    fig.savefig(destino, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(avaliar(), indent=2, ensure_ascii=False))
