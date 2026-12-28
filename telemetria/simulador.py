"""
Simulador de telemetria de frota com GABARITO (ground truth).

Gera pontos de GPS de veículos de entrega nas ruas reais do Ipiranga (São Paulo), seguindo o
grafo do OpenStreetMap (malha_osm.py), como um rastreador real enviaria (a cada 2 s em
movimento, heartbeat a cada 60 s parado com ignição desligada), e injeta:
  * ruído de posição proporcional ao HDOP, saltos de multipercurso, coordenadas (0,0),
    registros duplicados, fora de ordem e buracos de sinal (túneis);
  * frenagens e arrancadas bruscas, mais frequentes em motoristas agressivos e em
    4 cruzamentos perigosos (hotspots);
  * algumas viagens de uso indevido de madrugada (anomalias).

Como sabemos a verdade, cada etapa do pipeline pode ser medida (precisão, recall,
correlação). Esse é o ponto do projeto: não só construir, mas provar que funciona.
"""
from __future__ import annotations

import string
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .geo import metros_para_latlon
from . import malha_osm

FUSO_OFFSET_H = 3  # São Paulo = UTC-3 (sem horário de verão desde 2019)


@dataclass
class Motorista:
    motorista_id: str
    placa: str
    agressividade: float      # multiplica a velocidade desejada
    a_acel: float             # aceleração normal (m/s²)
    a_desac: float            # desaceleração normal (m/s²)
    freadas_por_hora: float   # taxa base de frenagens bruscas
    p_arrancada: float        # prob. de arrancada brusca ao sair de uma parada
    turno_noite: bool
    deposito: int


def _placa(rng):
    letras = string.ascii_uppercase
    return ("".join(rng.choice(list(letras), 3)) + str(rng.integers(0, 10))
            + rng.choice(list(letras)) + f"{rng.integers(0, 100):02d}")


def _criar_motoristas(n, rng):
    ms = []
    for k in range(n):
        ag = float(rng.uniform(0.92, 1.28))
        ms.append(Motorista(
            motorista_id=f"M{k + 1:03d}",
            placa=_placa(rng),
            agressividade=ag,
            a_acel=float(rng.uniform(1.0, 1.8)),
            a_desac=float(rng.uniform(1.3, 2.2)),
            freadas_por_hora=abs(float(0.3 + 7.0 * (ag - 0.92) + rng.normal(0, 0.25))),
            p_arrancada=float(np.clip(0.01 + 0.45 * (ag - 0.92) + rng.normal(0, 0.03), 0.0, 0.3)),
            turno_noite=bool(rng.random() < 0.25),
            deposito=k % 3,
        ))
    return ms


class _Trajeto:
    """Simula um trajeto no passo de 1 s com um modelo cinemático simples."""

    def __init__(self, xy, limites, motorista, rng, hotspots_xy, raio_hot=250.0,
                 agressividade_extra=1.0, cruzamentos=None, p_semaforo=0.055):
        self.xy = xy
        self.lim = limites / 3.6
        self.m = motorista
        self.rng = rng
        self.hot = hotspots_xy
        self.raio_hot = raio_hot
        self.ag = motorista.agressividade * agressividade_extra
        seg = np.diff(xy, axis=0)
        self.comp = np.hypot(seg[:, 0], seg[:, 1])
        self.cum = np.concatenate([[0], np.cumsum(self.comp)])
        self.dir = seg / self.comp[:, None]
        # restrições: (posição, vmax, espera_s)
        #   semáforo fechado só em cruzamento (no Ipiranga há ~13 cruzamentos por km; com
        #   p_semaforo = 0,055 dá ~0,7 parada por km); sem `cruzamentos`, todo vértice conta
        #   curva: reduz conforme o ângulo da conversão; queda de limite: reduz antes da placa
        rest = []
        for k in range(1, len(xy) - 1):
            giro = np.degrees(np.arccos(np.clip(np.dot(self.dir[k - 1], self.dir[k]), -1, 1)))
            pode_parar = True if cruzamentos is None else bool(cruzamentos[k])
            if pode_parar and rng.random() < (0.28 if cruzamentos is None else p_semaforo):
                rest.append([self.cum[k], 0.0, float(rng.uniform(15, 70))])
            elif giro > 60:
                rest.append([self.cum[k], 6.0, 0.0])
            elif giro > 30:
                rest.append([self.cum[k], 9.0, 0.0])
            elif self.lim[k] < self.lim[k - 1]:
                rest.append([self.cum[k], self.lim[k] * self.ag, 0.0])
        rest.append([self.cum[-1], 0.0, 0.0])             # fim da viagem
        self.rest = rest

    def posicao(self, s):
        k = min(np.searchsorted(self.cum, s, side="right") - 1, len(self.comp) - 1)
        k = max(k, 0)
        p = self.xy[k] + self.dir[k] * (s - self.cum[k])
        rumo = (np.degrees(np.arctan2(self.dir[k][0], self.dir[k][1])) + 360) % 360
        return p, k, rumo

    def rodar(self, t0, intervalo_s):
        rng, m = self.rng, self.m
        s, v, t = 0.0, 0.0, int(t0)
        ci = 0
        emerg, a_emerg = 0, 0.0
        arranc = 0
        pontos, eventos = [], []
        ruido_vel = 0.0
        while True:
            p, k, rumo = self.posicao(s)
            ruido_vel = 0.9 * ruido_vel + 0.1 * rng.normal(0, 0.3)
            vdes = self.lim[k] * self.ag * (1 + 0.05 * ruido_vel)
            permitido = np.inf
            for pos, vmax, _ in self.rest[ci:ci + 40]:
                if pos - s > 250:
                    break
                d = max(pos - s, 0.0)
                lim_d = np.sqrt(vmax ** 2 + 2 * 0.75 * m.a_desac * d)
                if vmax == 0.0:
                    lim_d = min(lim_d, 0.5 * d + 0.3)   # encosta suavemente na faixa de parada
                permitido = min(permitido, lim_d)
            alvo = min(vdes, permitido)

            dentro_hot = (len(self.hot) > 0 and
                          np.min(np.hypot(*(self.hot - p).T)) < self.raio_hot)
            taxa = m.freadas_por_hora * (25.0 if dentro_hot else 1.0) / 3600.0
            if emerg == 0 and v > 8.0 and rng.random() < taxa:
                emerg = int(rng.integers(2, 4))
                a_emerg = float(rng.uniform(4.5, 6.5))
                eventos.append(("freada_brusca", t, p.copy(), v))

            v_ant = v
            if emerg > 0:
                v = max(0.0, v - a_emerg)
                emerg -= 1
            elif v < alvo:
                # só conta arrancada se a via deixa acelerar (não logo antes de uma curva)
                if v < 1.0 and arranc == 0 and alvo >= 8.0 and rng.random() < m.p_arrancada:
                    arranc = 3
                    eventos.append(("arrancada_brusca", t, p.copy(), v))
                a = float(rng.uniform(3.8, 4.6)) if arranc > 0 else m.a_acel
                arranc = max(arranc - 1, 0)
                v = min(alvo, v + a)
            else:
                v = max(alvo, v - 2.6)        # desaceleração normal limitada (< limiar de evento)

            s_novo = s + v
            pos_r, vmax_r, espera = self.rest[ci]
            if s_novo >= pos_r and vmax_r == 0.0:
                s_novo, v = pos_r, 0.0
            s = s_novo

            if t % intervalo_s == 0:
                pontos.append((t, p[0], p[1], v, rumo, 1, round(self.lim[k] * 3.6, 1)))
            t += 1

            pos_r, vmax_r, espera = self.rest[ci]
            if s >= pos_r - 0.5:
                if vmax_r == 0.0:
                    v = 0.0
                    for _ in range(int(espera)):
                        if t % intervalo_s == 0:
                            pontos.append((t, p[0], p[1], 0.0, rumo, 1, round(self.lim[k] * 3.6, 1)))
                        t += 1
                ci += 1
                if ci >= len(self.rest):
                    break
        return pontos, eventos, t


def simular(n_veiculos=15, n_dias=10, inicio="2026-11-03", seed=42, intervalo_s=2):
    """
    Retorna (df_raw, gabarito). df_raw tem o formato que chegaria da API do rastreador.
    gabarito = dict com DataFrames: motoristas, viagens, eventos, hotspots, ruido.
    """
    rng = np.random.default_rng(seed)
    malha = malha_osm.padrao()
    motoristas = _criar_motoristas(n_veiculos, rng)
    cruz = malha.cruzamentos()                       # nós com 3+ vias, longe da borda

    def sortear_no():
        return cruz[int(rng.integers(len(cruz)))]

    # 3 depósitos espalhados pelo bairro (sudoeste, sudeste e norte do recorte)
    largura, altura = malha.xmax - malha.xmin, malha.ymax - malha.ymin
    depositos = [malha.mais_proximo(malha.xmin + fx * largura, malha.ymin + fy * altura, cruz)
                 for fx, fy in ((0.25, 0.22), (0.75, 0.25), (0.5, 0.8))]
    xy_dep = np.array([malha.no_xy(d) for d in depositos])
    clientes = []
    while len(clientes) < 45:                        # cliente não fica colado no depósito
        c = sortear_no()
        if np.hypot(*(xy_dep - malha.no_xy(c)).T).min() >= 500:
            clientes.append(c)
    # hotspots: 4 cruzamentos movimentados (sorteados entre os 60 mais usados pelas rotas),
    # a pelo menos 1,2 km um do outro
    uso = {}
    locais = depositos + clientes
    for _ in range(400):
        a, b = (locais[int(i)] for i in rng.choice(len(locais), 2, replace=False))
        nos = malha.rota(a, b)[0]
        for no in nos[1:-1]:
            if malha.grau[no] >= 3:
                uso[no] = uso.get(no, 0) + 1
    movimentados = sorted(uso, key=uso.get, reverse=True)[:60]
    hot_nos = []
    for k in rng.permutation(len(movimentados)):
        no = movimentados[int(k)]
        if all(np.hypot(*(malha.no_xy(no) - malha.no_xy(h))) >= 1200 for h in hot_nos):
            hot_nos.append(no)
        if len(hot_nos) == 4:
            break
    hot_xy = np.array([malha.no_xy(no) for no in hot_nos])

    linhas, ev_rows, viagens_rows = [], [], []
    dia0 = pd.Timestamp(inicio)
    vid = 0

    def parado(veic, xy, t_ini, dur_s, rumo):
        for t in range(int(t_ini), int(t_ini + dur_s), 60):
            linhas.append((veic.placa, veic.motorista_id, t, xy[0] + rng.normal(0, 6),
                           xy[1] + rng.normal(0, 6), 0.0, rumo, 0, True, np.nan))

    for m in motoristas:
        pref = rng.choice(len(clientes), 12, replace=False)   # carteira de clientes do veículo
        for d in range(n_dias):
            dia = dia0 + pd.Timedelta(days=d)
            if dia.day_of_week == 6:
                continue
            hora_ini = (20.0 if m.turno_noite else 7.0) + rng.uniform(0, 1.0)
            t = int((dia + pd.Timedelta(hours=hora_ini + FUSO_OFFSET_H)).timestamp())
            # rotas no bairro são curtas (~3 km), então o dia tem mais entregas
            #   (o turno da noite, das 20h, faz menos entregas e volta à base perto da meia-noite)
            if m.turno_noite:
                n_visitas = int(rng.integers(5, 9))
            else:
                n_visitas = int(rng.integers(4, 8) if dia.day_of_week == 5 else rng.integers(7, 13))
            paradas = [depositos[m.deposito]] + [clientes[c] for c in rng.choice(pref, n_visitas)] \
                + [depositos[m.deposito]]
            for a, b in zip(paradas[:-1], paradas[1:]):
                if a == b:
                    continue
                _, xy, lim, cz = malha.rota(a, b)
                tr = _Trajeto(xy, lim, m, rng, hot_xy, cruzamentos=cz)
                pts, evs, t_fim = tr.rodar(t, intervalo_s)
                vid += 1
                viagens_rows.append((vid, m.motorista_id, m.placa, t, t_fim, "normal"))
                linhas.extend((m.placa, m.motorista_id, tt, x, y, vv, rr, ig, True, lv)
                              for tt, x, y, vv, rr, ig, lv in pts)
                ev_rows.extend((m.motorista_id, tipo, tt, pp[0], pp[1], vv * 3.6, vid)
                               for tipo, tt, pp, vv in evs)
                # entrega: 8-25 min; volta à base: descarga e conferência, 45-90 min
                dur = rng.uniform(45, 90) * 60 if b == depositos[m.deposito] else rng.uniform(8, 25) * 60
                parado(m, xy[-1], t_fim, dur, pts[-1][4] if pts else 0.0)
                t = int(t_fim + dur)

    # Uso indevido: 4 viagens de madrugada, em alta velocidade, ida e volta do depósito
    for _ in range(4):
        m = motoristas[int(rng.integers(0, n_veiculos))]
        dia = dia0 + pd.Timedelta(days=int(rng.integers(0, n_dias)))
        t = int((dia + pd.Timedelta(hours=float(rng.uniform(1.5, 3.0)) + FUSO_OFFSET_H)).timestamp())
        destino = sortear_no()
        for a, b in [(depositos[m.deposito], destino), (destino, depositos[m.deposito])]:
            _, xy, lim, cz = malha.rota(a, b)
            tr = _Trajeto(xy, lim, m, rng, hot_xy, agressividade_extra=1.35, cruzamentos=cz)
            pts, evs, t_fim = tr.rodar(t, intervalo_s)
            vid += 1
            viagens_rows.append((vid, m.motorista_id, m.placa, t, t_fim, "uso_indevido"))
            linhas.extend((m.placa, m.motorista_id, tt, x, y, vv, rr, ig, True, lv)
                          for tt, x, y, vv, rr, ig, lv in pts)
            ev_rows.extend((m.motorista_id, tipo, tt, pp[0], pp[1], vv * 3.6, vid)
                           for tipo, tt, pp, vv in evs)
            parado(m, xy[-1], t_fim, 600, 0.0)
            t = int(t_fim + 600)

    # Roubos/furtos: 6 veículos levados do depósito de madrugada, 1 dia após o período.
    #   "reboque": anda com ignição desligada (guincho / prancha)
    #   "jammer": bloqueador de sinal, o rastreador fica mudo e reaparece longe
    roubos_rows = []
    t_fim_periodo = int((dia0 + pd.Timedelta(days=n_dias + 1, hours=3 + FUSO_OFFSET_H)).timestamp())
    for k, idx in enumerate(rng.choice(n_veiculos, min(6, n_veiculos), replace=False)):
        m = motoristas[int(idx)]
        modo = "reboque" if k % 2 == 0 else "jammer"
        t = t_fim_periodo + int(rng.integers(0, 7200))
        dep = depositos[m.deposito]
        xy_dep = malha.no_xy(dep)
        parado(m, xy_dep, t - 3600, 3600, 0.0)            # estava estacionado
        destino = sortear_no()
        while np.hypot(*(malha.no_xy(destino) - xy_dep)) < 2500:   # levado para longe da base
            destino = sortear_no()
        _, xy, lim, cz = malha.rota(dep, destino)
        tr = _Trajeto(xy, lim, m, rng, np.zeros((0, 2)), cruzamentos=cz,
                      agressividade_extra=0.75 if modo == "reboque" else 1.2)
        pts, _, t_fim = tr.rodar(t, intervalo_s)
        if modo == "reboque":
            novos = [(m.placa, m.motorista_id, tt, x, y, vv, rr, 0, True, lv)
                     for tt, x, y, vv, rr, _, lv in pts]
        else:
            corte_ini, corte_fim = t + 40, t_fim - 60       # mudo quase o trajeto todo
            novos = [(m.placa, m.motorista_id, tt, x, y, vv, rr, 1, True, lv)
                     for tt, x, y, vv, rr, _, lv in pts if tt < corte_ini or tt > corte_fim]
        for linha in novos:
            linhas.append(linha)
        parado(m, xy[-1], t_fim, 1800, 0.0)               # desmanche / ponto de entrega
        vid += 1
        roubos_rows.append((vid, m.motorista_id, m.placa, modo, t, t_fim))

    df = pd.DataFrame(linhas, columns=["placa", "motorista_id", "t", "x", "y", "v_ms",
                                       "direcao", "ignicao", "valido", "limite_verd"])
    df["ignicao"] = df["ignicao"].astype(int)
    df = df.sort_values(["placa", "t"]).reset_index(drop=True)
    df["x_verd"], df["y_verd"] = df["x"], df["y"]     # posição verdadeira, antes do ruído
    df = _injetar_ruido(df, rng)

    lat, lon = metros_para_latlon(df["x"].to_numpy(), df["y"].to_numpy(), malha.lat0, malha.lon0)
    df["lat"], df["lon"] = np.round(lat, 6), np.round(lon, 6)
    zero = df["ruido"] == "zero"
    df.loc[zero, ["lat", "lon"]] = 0.0
    df["velocidade_kmh"] = np.round(np.clip(df["v_ms"] * 3.6 + rng.normal(0, 0.8, len(df)), 0, None), 1)
    df.loc[df["v_ms"] == 0, "velocidade_kmh"] = 0.0
    df["ts"] = pd.to_datetime(df["t"], unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["direcao"] = np.round(df["direcao"], 0)

    raw = df[["placa", "motorista_id", "ts", "lat", "lon", "velocidade_kmh", "direcao",
              "hdop", "satelites", "ignicao"]].copy()

    ev = pd.DataFrame(ev_rows, columns=["motorista_id", "tipo", "t", "x", "y", "vel_kmh", "viagem_verdade"])
    ev["lat"], ev["lon"] = metros_para_latlon(ev["x"], ev["y"], malha.lat0, malha.lon0)
    hot_lat, hot_lon = metros_para_latlon(hot_xy[:, 0], hot_xy[:, 1], malha.lat0, malha.lon0)
    gabarito = {
        "motoristas": pd.DataFrame([m.__dict__ for m in motoristas]),
        "viagens": pd.DataFrame(viagens_rows, columns=["viagem_verdade", "motorista_id", "placa",
                                                        "t_ini", "t_fim", "tipo"]),
        "eventos": ev.drop(columns=["x", "y"]),
        "hotspots": pd.DataFrame({"lat": hot_lat, "lon": hot_lon}),
        "roubos": pd.DataFrame(roubos_rows, columns=["viagem_verdade", "motorista_id", "placa", "modo",
                                                     "t_ini", "t_fim"]),
        "ruido": df[["placa", "ts", "ruido"]],
        # posição e limite verdadeiros de cada ponto (para medir Kalman e map matching)
        "posicoes": _posicoes_verdadeiras(df, malha),
    }
    return raw, gabarito


def _posicoes_verdadeiras(df, malha):
    lat, lon = metros_para_latlon(df["x_verd"].to_numpy(), df["y_verd"].to_numpy(), malha.lat0, malha.lon0)
    out = pd.DataFrame({"placa": df["placa"], "ts": df["ts"], "lat_verd": lat, "lon_verd": lon,
                        "v_ms": df["v_ms"], "limite_verd": df["limite_verd"]})
    return out.drop_duplicates(["placa", "ts"]).reset_index(drop=True)


def _injetar_ruido(df, rng):
    n = len(df)
    # HDOP "normal" entre ~0,8 e 2,5; ruído de posição ~ 2,5 m x HDOP
    hdop = np.clip(rng.gamma(4.0, 0.3, n), 0.6, 4.0)
    df["x"] = df["x"] + rng.normal(0, 1, n) * 2.5 * hdop
    df["y"] = df["y"] + rng.normal(0, 1, n) * 2.5 * hdop
    df["ruido"] = "ok"

    # Saltos de multipercurso (0,4%): 70% com HDOP alto, 30% com HDOP "bom" (só o filtro de velocidade pega)
    salto = rng.random(n) < 0.004
    ang = rng.uniform(0, 2 * np.pi, n)
    dist = rng.uniform(300, 3000, n)
    df.loc[salto, "x"] += (np.cos(ang) * dist)[salto]
    df.loc[salto, "y"] += (np.sin(ang) * dist)[salto]
    hdop_alto = salto & (rng.random(n) < 0.7)
    hdop[hdop_alto] = rng.uniform(6, 20, hdop_alto.sum())
    df.loc[salto, "ruido"] = "salto"

    zero = (~salto) & (rng.random(n) < 0.001)
    df.loc[zero, "ruido"] = "zero"

    df["hdop"] = np.round(hdop, 1)
    df["satelites"] = np.clip(np.round(14 - 1.8 * hdop + rng.normal(0, 1, n)), 3, 16).astype(int)

    # Túneis: 25 buracos de 60-180 s em movimento
    mov = np.flatnonzero(df["v_ms"].to_numpy() > 5)
    remover = np.zeros(n, bool)
    for ini in rng.choice(mov, 25, replace=False):
        remover[ini: ini + int(rng.integers(30, 90))] = True
    df = df.loc[~remover].copy()

    # Duplicados (1%) e fora de ordem (embaralha blocos pequenos)
    dup = df.sample(frac=0.01, random_state=int(rng.integers(1e9)))
    dup = dup.assign(ruido=np.where(dup["ruido"] == "ok", "duplicado", dup["ruido"]))
    df = pd.concat([df, dup])
    df = df.sample(frac=1.0, random_state=int(rng.integers(1e9)))   # API entrega fora de ordem
    return df.reset_index(drop=True)
