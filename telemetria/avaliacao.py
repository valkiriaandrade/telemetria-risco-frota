"""
Avaliação contra o gabarito do simulador. Em dados reais não existe gabarito completo;
o equivalente seria: amostra rotulada à mão (saltos, viagens), eventos confirmados por
acelerômetro/câmera e sinistros reais para validar o score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .geo import haversine_m, segundos_epoca
from .lgpd import pseudonimizar


def _pr(vp, n_det, n_real):
    prec = vp / n_det if n_det else np.nan
    rec = vp / n_real if n_real else np.nan
    return round(float(prec), 3), round(float(rec), 3)


def avaliar(gab: dict, descartados, viagens, ev, zonas, score, anom, alertas=None,
            clusters=None) -> dict:
    res = {}
    # 1) saltos de GPS
    r = gab["ruido"].copy()
    r["veiculo_id"] = r["placa"].map(lambda p: pseudonimizar(p, "V"))
    r["ts"] = pd.to_datetime(r["ts"], utc=True)
    real = set(map(tuple, r.loc[r["ruido"] == "salto", ["veiculo_id", "ts"]].to_numpy()))
    det = set(map(tuple, descartados.loc[descartados["motivo_descarte"].isin(["hdop_alto", "salto"]),
                                         ["veiculo_id", "ts"]].to_numpy()))
    vp = len(real & det)
    res["saltos_gps"] = dict(zip(["precisao", "recall"], _pr(vp, len(det), len(real))),
                             reais=len(real), detectados=len(det))

    # 2) viagens (casamento por sobreposição de tempo no mesmo veículo)
    gv = gab["viagens"].copy()
    gv["veiculo_id"] = gv["placa"].map(lambda p: pseudonimizar(p, "V"))
    dv = viagens.assign(t_ini=segundos_epoca(viagens["inicio"]),
                        t_fim=segundos_epoca(viagens["fim"]))
    m = gv.merge(dv[["viagem_id", "veiculo_id", "t_ini", "t_fim"]], on="veiculo_id", suffixes=("", "_d"))
    sobre = (np.minimum(m["t_fim"], m["t_fim_d"]) - np.maximum(m["t_ini"], m["t_ini_d"])).clip(lower=0)
    m["sobrep"] = sobre / (m["t_fim"] - m["t_ini"])
    melhor = m[m["sobrep"] >= 0.5].sort_values("sobrep", ascending=False)
    pares = melhor.drop_duplicates("viagem_verdade").drop_duplicates("viagem_id")
    p_, r_ = _pr(len(pares), len(dv), len(gv))
    res["viagens"] = {"reais": len(gv), "detectadas": len(dv), "precisao": p_, "recall": r_}

    # 3) eventos bruscos (mesmo motorista, até 6 s de diferença)
    ge = gab["eventos"].copy()
    ge["motorista_id"] = ge["motorista_id"].map(lambda p: pseudonimizar(p, "D"))
    for tipo in ["freada_brusca", "arrancada_brusca"]:
        a = ge[ge["tipo"] == tipo]
        b = ev[ev["tipo"] == tipo]
        casados = 0
        usados = set()
        for mot, ga in a.groupby("motorista_id"):
            tb = b.loc[b["motorista_id"] == mot, "t"].to_numpy()
            idx_b = b.index[b["motorista_id"] == mot].to_numpy()
            for t in ga["t"].to_numpy():
                c = np.flatnonzero(np.abs(tb - t) <= 6)
                c = [i for i in idx_b[c] if i not in usados]
                if c:
                    usados.add(c[0])
                    casados += 1
        p_, r_ = _pr(casados, len(b), len(a))
        res[tipo] = {"reais": len(a), "detectados": len(b), "precisao": p_, "recall": r_}

    # 4) hotspots recuperados pelas zonas H3
    pub = zonas[zonas["publicavel"]].reset_index(drop=True)
    pos = []
    for _, h in gab["hotspots"].iterrows():
        d = haversine_m(h["lat"], h["lon"], pub["lat"].to_numpy(), pub["lon"].to_numpy())
        perto = np.flatnonzero(d <= 300)
        pos.append(int(perto.min()) + 1 if len(perto) else None)
    res["hotspots"] = {"posicao_no_ranking": pos, "hexagonos_publicaveis": len(pub),
                       "no_top_10": int(sum(1 for x in pos if x and x <= 10))}

    # 4b) hotspots recuperados pelos pontos críticos de DBSCAN / HDBSCAN
    if clusters is not None and len(clusters):
        for metodo, cl in clusters.groupby("metodo"):
            cl = cl.reset_index(drop=True)
            achados = []
            for _, h in gab["hotspots"].iterrows():
                d = haversine_m(h["lat"], h["lon"], cl["lat"].to_numpy(), cl["lon"].to_numpy())
                perto = np.flatnonzero(d <= 300)
                achados.append(int(perto.min()) + 1 if len(perto) else None)
            res[f"hotspots_{metodo}"] = {"posicao_por_n_eventos": achados,
                                         "pontos_criticos": len(cl),
                                         "recuperados": int(sum(x is not None for x in achados))}

    # 5) score x agressividade real
    gm = gab["motoristas"].copy()
    gm["motorista_id"] = gm["motorista_id"].map(lambda p: pseudonimizar(p, "D"))
    s = score.merge(gm[["motorista_id", "agressividade"]], on="motorista_id")
    res["score"] = {
        "spearman_score_total": round(float(spearmanr(s["score_risco"], s["agressividade"])[0]), 3),
        "spearman_comportamento": round(float(spearmanr(s["sub_comportamento"], s["agressividade"])[0]), 3),
    }

    # 6) uso indevido detectado pelo Isolation Forest
    indev = pares.merge(gv[["viagem_verdade", "tipo"]], on="viagem_verdade", suffixes=("_x", ""))
    ids = set(indev.loc[indev["tipo"] == "uso_indevido", "viagem_id"])
    flag = set(anom.loc[anom["anomala"], "viagem_id"])
    rank = anom.sort_values("score_anomalia", ascending=False)["viagem_id"].reset_index(drop=True)
    res["uso_indevido"] = {"viagens_reais": int((gv["tipo"] == "uso_indevido").sum()),
                           "encontradas_no_segmento": len(ids),
                           "sinalizadas_como_anomalas": len(ids & flag),
                           "total_sinalizadas": len(flag),
                           "posicoes_no_ranking": sorted(int(rank[rank == i].index[0]) + 1 for i in ids)}

    # 7) roubos: detecção e tempo até o primeiro alerta
    if alertas is not None and "roubos" in gab:
        rb = gab["roubos"].copy()
        rb["veiculo_id"] = rb["placa"].map(lambda p: pseudonimizar(p, "V"))
        a = alertas.assign(t_alerta=segundos_epoca(alertas["ts_alerta"])) if len(alertas) else alertas
        casos, usados = [], set()
        for _, r in rb.iterrows():
            c = a[(a["veiculo_id"] == r["veiculo_id"]) & (a["t_alerta"] >= r["t_ini"] - 60)
                  & (a["t_alerta"] <= r["t_fim"] + 600)] if len(a) else a
            usados |= set(c.index)
            casos.append({"modo": r["modo"], "detectado": bool(len(c)),
                          "minutos_ate_alerta": round(float((c["t_alerta"].min() - r["t_ini"]) / 60), 1)
                          if len(c) else None,
                          "tipos": sorted(set(c["tipo"])) if len(c) else []})
        oc_reais = set(a.loc[list(usados), "ocorrencia_id"]) if usados else set()
        oc_total = set(a["ocorrencia_id"]) if len(a) else set()
        res["roubos"] = {"casos": casos, "detectados": sum(c["detectado"] for c in casos),
                         "reais": len(rb), "ocorrencias_geradas": len(oc_total),
                         "ocorrencias_falsas": len(oc_total - oc_reais)}
    return res


def avaliar_posicao_e_vias(gab: dict, pontos: pd.DataFrame, p_viagem: pd.DataFrame) -> dict:
    """
    Compara, contra a posição e o limite verdadeiros do simulador:
      * suavização: bruto x mediana móvel x Kalman (só ida) x Kalman + RTS (erro em metros);
      * map matching: via mais próxima x mais próxima + rumo x HMM x HMM + rumo (% de pontos
        com o limite de velocidade certo).
    Só pontos em movimento (> 2 m/s), onde a suavização e o map matching importam.
    """
    from .kalman import kalman_trajetorias
    from . import malha_osm
    if "posicoes" not in gab:
        return {}
    g = gab["posicoes"].copy()
    g["veiculo_id"] = g["placa"].map(lambda p: pseudonimizar(p, "V"))
    g["ts"] = pd.to_datetime(g["ts"], utc=True)
    g = g.drop(columns="placa")
    m = pontos.merge(g, on=["veiculo_id", "ts"], how="inner")
    m["lat_kf_ida"], m["lon_kf_ida"] = kalman_trajetorias(m, suavizar=False)
    mov = m[m["v_ms"] > 2]
    suav = {}
    for nome, (a, b) in {"bruto": ("lat", "lon"), "mediana_movel": ("lat_mediana", "lon_mediana"),
                         "kalman_so_ida": ("lat_kf_ida", "lon_kf_ida"),
                         "kalman_rts": ("lat_suave", "lon_suave")}.items():
        e = haversine_m(mov[a].to_numpy(), mov[b].to_numpy(), mov["lat_verd"].to_numpy(), mov["lon_verd"].to_numpy())
        suav[nome] = {"rmse_m": round(float(np.sqrt(np.mean(e ** 2))), 2),
                      "p95_m": round(float(np.percentile(e, 95)), 2)}

    pv = p_viagem.merge(g[["veiculo_id", "ts", "limite_verd", "v_ms"]], on=["veiculo_id", "ts"])
    pv = pv[(pv["v_ms"] > 2) & pv["limite_verd"].notna()].sort_values(["viagem_id", "t"])
    verdade = pv["limite_verd"].round().to_numpy()
    malha = malha_osm.padrao()
    mm = {}
    lim, _, _ = malha.map_matching(pv["lat_suave"], pv["lon_suave"])
    mm["via_mais_proxima"] = lim
    lim, _, _ = malha.map_matching(pv["lat_suave"], pv["lon_suave"], pv["direcao"], pv["velocidade_kmh"])
    mm["mais_proxima_com_rumo"] = lim
    lim, _, _ = malha.map_matching_hmm(pv["lat_suave"], pv["lon_suave"], pv["viagem_id"])
    mm["hmm_viterbi"] = lim
    mm["hmm_viterbi_com_rumo"] = pv["limite_kmh"].to_numpy()
    acertos = {k: round(100 * float(np.mean(v == verdade)), 2) for k, v in mm.items()}
    return {"suavizacao_gps": suav, "map_matching_pct_limite_certo": acertos, "pontos_avaliados": len(pv)}


def avaliar_cercas(gab: dict, alertas_cerca: pd.DataFrame) -> dict:
    """Quantas saídas de madrugada da base (roubos + uso indevido) a cerca pegou, e quantos falsos."""
    if not len(alertas_cerca):
        return {"alertas": 0}
    a = alertas_cerca.assign(t=segundos_epoca(alertas_cerca["ts_alerta"]))
    usados, res = set(), {}
    gv = gab["viagens"]
    ida = gv[gv["tipo"] == "uso_indevido"].iloc[::2]          # cada caso = ida + volta; a saída é a ida
    for nome, df in (("roubos", gab.get("roubos", pd.DataFrame())), ("uso_indevido", ida)):
        achou = 0
        for r in df.itertuples():
            v = pseudonimizar(r.placa, "V")
            c = a.index[(a["veiculo_id"] == v) & (a["t"] >= r.t_ini - 120) & (a["t"] <= r.t_fim)]
            usados |= set(c)
            achou += int(len(c) > 0)
        res[nome] = {"casos": len(df), "detectados": achou}
    res["alertas"] = len(a)
    res["falsos"] = len(a) - len(usados)
    return res


def avaliar_glm_sinistros(gab, tab_sin):
    """Frequência esperada de sinistro por km (GLM) x agressividade real dos motoristas."""
    gm = gab["motoristas"].copy()
    gm["motorista_id"] = gm["motorista_id"].map(lambda p: pseudonimizar(p, "D"))
    s = tab_sin.merge(gm[["motorista_id", "agressividade"]], on="motorista_id")
    return {"spearman_glm_sinistros_por_km": round(float(spearmanr(s["sinistros_por_10mil_km"],
                                                                   s["agressividade"])[0]), 3)}
