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
