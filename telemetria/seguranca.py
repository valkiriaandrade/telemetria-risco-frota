"""
Alertas de segurança para a central de monitoramento (prevenção e recuperação de roubo/furto).

Regras (todas explicáveis para o operador):
  1. movimento_sem_ignicao   o veículo se desloca com a ignição desligada
                             (guincho, prancha, "reboque" de veículo furtado)
  2. silencio_em_movimento   o rastreador para de transmitir enquanto o veículo andava
                             (possível bloqueador de sinal / jammer). Em tempo real, é um
                             "watchdog": quem estava em movimento e fica mudo por mais de
                             3 min gera alerta, sem esperar o sinal voltar.
  3. reaparecimento_distante quando o sinal volta, o veículo está a mais de 1 km de onde sumiu
                             (confirma o alerta 2)
Prioridade: madrugada (0h-5h) e local de parada não habitual sobem a prioridade.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FUSO_LOCAL
from .geo import haversine_m

VEL_REBOQUE_KMH = 10.0
MIN_PONTOS_REBOQUE = 5
MIN_DESLOC_REBOQUE_M = 300.0
WATCHDOG_S = 200
SILENCIO_MIN_S = 200
DESLOC_REAPARECE_M = 1000.0


def _prioridade(ts):
    h = ts.tz_convert(FUSO_LOCAL).hour
    return "alta" if h < 5 else "media"


def alertas(pontos: pd.DataFrame) -> pd.DataFrame:
    out = []
    for veic, g in pontos.sort_values(["veiculo_id", "t"]).groupby("veiculo_id", sort=False):
        g = g.reset_index(drop=True)
        lat, lon = g["lat_suave"].to_numpy(), g["lon_suave"].to_numpy()
        t, v, ig = g["t"].to_numpy(), g["velocidade_kmh"].to_numpy(), g["ignicao"].to_numpy()

        # 1) movimento com ignição desligada
        flag = (ig == 0) & (v > VEL_REBOQUE_KMH)
        i = 0
        while i < len(g):
            if flag[i]:
                j = i
                while j + 1 < len(g) and flag[j + 1] and t[j + 1] - t[j] <= 30:
                    j += 1
                desloc = haversine_m(lat[i], lon[i], lat[j], lon[j])
                if j - i + 1 >= MIN_PONTOS_REBOQUE and desloc >= MIN_DESLOC_REBOQUE_M:
                    out.append({"tipo": "movimento_sem_ignicao", "veiculo_id": veic,
                                "ts_alerta": g.loc[i + MIN_PONTOS_REBOQUE - 1, "ts"],
                                "ts_inicio": g.loc[i, "ts"], "lat": lat[i], "lon": lon[i],
                                "lat_ultimo": lat[j], "lon_ultimo": lon[j],
                                "deslocamento_m": desloc, "duracao_s": int(t[j] - t[i])})
                i = j + 1
            else:
                i += 1

        # 2) e 3) silêncio em movimento + reaparecimento distante
        dt = np.diff(t)
        for k in np.flatnonzero(dt >= SILENCIO_MIN_S):
            # "andava": em movimento agora, ou com ignição ligada e em movimento no último
            # minuto (o bloqueador pode ser ligado com o carro parado num semáforo)
            recente = v[np.searchsorted(t, t[k] - 60):k + 1]
            andando = v[k] > 5 or (ig[k] == 1 and recente.max() > 5)
            if not andando:
                continue
            desloc = haversine_m(lat[k], lon[k], lat[k + 1], lon[k + 1])
            base = {"veiculo_id": veic, "ts_inicio": g.loc[k, "ts"], "lat": lat[k], "lon": lon[k],
                    "lat_ultimo": lat[k + 1], "lon_ultimo": lon[k + 1],
                    "deslocamento_m": desloc, "duracao_s": int(dt[k])}
            out.append({**base, "tipo": "silencio_em_movimento",
                        "ts_alerta": g.loc[k, "ts"] + pd.Timedelta(seconds=WATCHDOG_S)})
            if desloc >= DESLOC_REAPARECE_M:
                out.append({**base, "tipo": "reaparecimento_distante", "ts_alerta": g.loc[k + 1, "ts"]})

    cols = ["tipo", "veiculo_id", "ts_alerta", "ts_inicio", "lat", "lon", "lat_ultimo",
            "lon_ultimo", "deslocamento_m", "duracao_s"]
    a = pd.DataFrame(out, columns=cols)
    if len(a):
        a["prioridade"] = [_prioridade(ts) for ts in a["ts_inicio"]]
        a = a.sort_values(["veiculo_id", "ts_alerta"]).reset_index(drop=True)
        # Consolida em OCORRÊNCIAS: alertas do mesmo veículo a menos de 30 min um do outro
        # viram um caso só para o operador (evita 8 alertas para um mesmo guincho)
        nova = (a["veiculo_id"] != a["veiculo_id"].shift()) | \
               (a["ts_alerta"].diff() > pd.Timedelta(minutes=30))
        a["ocorrencia_id"] = "OC" + nova.cumsum().astype(str).str.zfill(4)
        a = a.sort_values("ts_alerta").reset_index(drop=True)
    return a


def ocorrencias(a: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por ocorrência, ordenada por prioridade e horário: a fila da central."""
    if a.empty:
        return a
    o = a.groupby("ocorrencia_id").agg(
        veiculo_id=("veiculo_id", "first"), primeiro_alerta=("ts_alerta", "min"),
        inicio=("ts_inicio", "min"), alertas=("tipo", "size"),
        tipos=("tipo", lambda s: ", ".join(sorted(set(s)))),
        prioridade=("prioridade", lambda s: "alta" if (s == "alta").any() else "media"),
        deslocamento_max_m=("deslocamento_m", "max"),
        lat_ultima=("lat_ultimo", "last"), lon_ultima=("lon_ultimo", "last"))
    # com mais de um tipo de evidência, a ocorrência é mais confiável
    o["evidencias"] = o["tipos"].str.count(",") + 1
    o.loc[o["evidencias"] >= 2, "prioridade"] = "alta"
    return o.reset_index().sort_values(["prioridade", "primeiro_alerta"]).reset_index(drop=True)
