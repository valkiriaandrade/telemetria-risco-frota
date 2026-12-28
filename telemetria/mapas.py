"""Mapa interativo (folium) e figuras estáticas (matplotlib) para o relatório."""
from __future__ import annotations

from pathlib import Path

import folium
import h3
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# As figuras têm de 7,5 a 15,6 pol de largura e aparecem reduzidas no README e nos slides
# (70% a 90% do tamanho). Com estas fontes, o texto fica com 10 a 13 pt depois de reduzido.
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 13,
                     "ytick.labelsize": 13, "legend.fontsize": 13, "figure.titlesize": 16})

from .config import RELATORIO  # noqa: E402
from .lgpd import pseudonimizar  # noqa: E402

NIVEL = {"alto": "alto", "medio": "médio", "baixo": "baixo"}
CORES = {"alto": "#c0392b", "medio": "#e67e22", "baixo": "#f4d03f"}
# azul, para não confundir com o amarelo-laranja-vermelho das zonas de risco
ESCALA_EXCESSO = ["#deebf7", "#6baed6", "#08306b"]
# viagens anômalas: faixa cinza larga e clara, desenhada por baixo, para os trajetos de roubo
# (muitas vezes a mesma viagem) continuarem visíveis por cima
COR_ANOMALA = "#5d6d7e"

# Nomes das camadas como aparecem no painel; a legenda usa os mesmos textos para saber o que mostrar.
C_ZONAS = "Zonas de risco"
C_VEL = "Velocidade acima do limite"
C_TRAJ = "Trajetos dos alertas de roubo"
C_ALERTAS = "Alertas de roubo e furto"
C_CERCAS = "Cercas eletrônicas das bases"
C_ANOM = "Viagens anômalas"
C_FREADAS = "Freadas bruscas"
C_DBSCAN = "Pontos críticos (DBSCAN)"
C_DESCARTE = "Pontos descartados (GPS)"
C_GABARITO = "Cruzamentos perigosos (gabarito)"
TIPO_ALERTA = {"silencio_em_movimento": "sinal perdido em movimento",
               "reaparecimento_distante": "reapareceu longe de onde sumiu",
               "movimento_sem_ignicao": "movimento com a ignição desligada"}
MOTIVO_ANOMALIA = {"n_freada_brusca": "muitas freadas bruscas", "desvio_horario_h": "horário fora do comum",
                   "duracao_min": "duração fora do comum", "vel_max_kmh": "velocidade máxima alta"}
DESCARTE = {"salto": "salto de GPS", "hdop_alto": "sinal fraco (HDOP alto)"}
TIPO_EVENTO = {"freada_brusca": "freada brusca", "arrancada_brusca": "arrancada brusca",
               "excesso_velocidade": "excesso de velocidade"}


def _br(x, casas=1):
    """Número com vírgula decimal, como se escreve no Brasil."""
    return f"{x:,.{casas}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def _tipos(grupo):
    return ", ".join(sorted(TIPO_ALERTA.get(t, t) for t in set(grupo["tipo"])))
FIG = RELATORIO / "figuras"


def mapa_zonas(p, ev, zonas, anom, descartados, gab=None, destino=None, alertas=None, ev_db=None,
               pontos=None, cercas=None, alertas_cerca=None):
    destino = destino or RELATORIO / "mapa_zonas_risco.html"
    centro = [p["lat_suave"].mean(), p["lon_suave"].mean()]
    # Fundo cinza claro da Esri, sem chave de API (os da CARTO passaram a exigir chave, e os tiles do
    # openstreetmap.org bloqueiam páginas abertas direto do arquivo, sem cabeçalho Referer). Um fundo
    # colorido foi testado e saiu: avenidas laranja e bege se confundiam com os hexágonos.
    # max_native_zoom: acima do último nível que existe, o Leaflet amplia o tile em vez de sumir.
    esri = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
    m = folium.Map(location=centro, zoom_start=14, tiles=None, max_zoom=19)
    folium.TileLayer(esri.format("Canvas/World_Light_Gray_Base"), name="Ruas (cinza claro)",
                     attr="Esri, HERE, Garmin, © OpenStreetMap contributors",
                     max_native_zoom=16, max_zoom=19, control=False).add_to(m)
    # nomes dos bairros sempre ligados, num painel acima dos hexágonos (400) e abaixo dos pinos (600);
    # os nomes das ruas já vêm no fundo e aparecem através dos hexágonos (mix-blend-mode, no fim);
    # o painel não captura cliques, então as dicas dos hexágonos continuam funcionando
    folium.map.CustomPane("rotulos", z_index=450, pointer_events=False).add_to(m)
    folium.TileLayer(esri.format("Canvas/World_Light_Gray_Reference"), name="Nomes dos bairros", attr="Esri",
                     overlay=True, control=False, max_native_zoom=16, max_zoom=19, pane="rotulos").add_to(m)

    grupos = []  # entram no mapa no fim, na ordem do painel e da legenda
    camada = folium.FeatureGroup(name=C_ZONAS)
    for _, z in zonas[zonas["nivel"].isin(["alto", "medio", "baixo"])].iterrows():
        borda = [list(c) for c in h3.cell_to_boundary(z["h3"])]
        folium.Polygon(
            borda, color=None, fill=True, fill_color=CORES[z["nivel"]],
            fill_opacity=0.65 if z["nivel"] != "baixo" else 0.15,
            tooltip=(f"<b>Risco {NIVEL[z['nivel']]}</b><br>{_br(z['eventos'], 0)} eventos em {_br(z['km'], 0)} km"
                     f"<br>taxa ajustada: {_br(z['taxa_eb_100km'])} a cada 100 km"
                     f"<br>{_br(z['risco_relativo'])} vezes a média"
                     f"<br>{z['veiculos']} veículos"),
        ).add_to(camada)
    grupos.append(camada)

    fr = folium.FeatureGroup(name=C_FREADAS, show=False)
    for _, e in ev[ev["tipo"] == "freada_brusca"].iterrows():
        folium.CircleMarker([e["lat"], e["lon"]], radius=3, color="#8e44ad", fill=True, fill_opacity=0.8,
                            tooltip=f"freada de {_br(e['acel_ms2'])} m/s² a {_br(e['velocidade_kmh'], 0)} km/h").add_to(fr)
    grupos.append(fr)

    if ev_db is not None:
        # sem roxo, rosa ou vermelho, que já são das freadas, das cercas e dos alertas
        paleta = ["#1f77b4", "#2ca02c", "#17becf", "#bcbd22", "#8c564b", "#003f5c"]
        db = folium.FeatureGroup(name=C_DBSCAN, show=False)
        for _, e in ev_db[ev_db["cluster"] >= 0].iterrows():
            folium.CircleMarker([e["lat"], e["lon"]], radius=4, color=paleta[int(e["cluster"]) % len(paleta)],
                                fill=True, fill_opacity=0.8,
                                tooltip=f"grupo {int(e['cluster'])} · {TIPO_EVENTO.get(e['tipo'], e['tipo'])}").add_to(db)
        grupos.append(db)

    sj = folium.FeatureGroup(name=C_DESCARTE, show=False)
    for _, d in descartados[descartados["motivo_descarte"].isin(["salto", "hdop_alto"])].iterrows():
        folium.CircleMarker([d["lat"], d["lon"]], radius=2, color="#7f8c8d", weight=1, fill=True, fill_opacity=0.8,
                            tooltip=f"{DESCARTE[d['motivo_descarte']]}, HDOP {_br(d['hdop'])}").add_to(sj)
    grupos.append(sj)

    an = folium.FeatureGroup(name=C_ANOM, show=False)
    pts = p[p["viagem_id"].isin(anom.loc[anom["anomala"], "viagem_id"])]
    for vid, g in pts.groupby("viagem_id"):
        info = anom.loc[anom["viagem_id"] == vid].iloc[0]
        for gt in _trechos_com_sinal(g):
            folium.PolyLine(gt[["lat_suave", "lon_suave"]].to_numpy(), color=COR_ANOMALA, weight=7, opacity=.45,
                            tooltip=f"viagem {vid}<br>início {info['inicio'].tz_convert('America/Sao_Paulo'):%d/%m %H:%M}"
                                    f" (horário de Brasília)<br>motivo principal: "
                                    f"{MOTIVO_ANOMALIA.get(info['principal_motivo'], info['principal_motivo'])}").add_to(an)
    grupos.append(an)

    import branca.colormap as cm
    vel = velocidade_por_hex(p)
    escala = cm.LinearColormap(ESCALA_EXCESSO, vmin=0, vmax=max(vel["pct_excesso"].quantile(0.95), 1),
                               caption="% dos registros mais de 10% acima do limite")
    vc = folium.FeatureGroup(name=C_VEL, show=False)
    for _, r in vel.iterrows():
        folium.Polygon([list(c) for c in h3.cell_to_boundary(r["h3"])], color=None, fill=True,
                       fill_color=escala(min(r["pct_excesso"], escala.vmax)), fill_opacity=0.75,
                       tooltip=(f"velocidade média {_br(r['vel_media'], 0)} km/h · limite {_br(r['limite'], 0)} km/h"
                                f"<br>{_br(r['pct_excesso'], 0)}% dos registros mais de 10% acima do limite · {r['veiculos']} veículos")).add_to(vc)
    grupos.append(vc)

    if alertas is not None and len(alertas) and pontos is not None:
        tr = folium.FeatureGroup(name=C_TRAJ, show=True)
        for oc, grupo in alertas.groupby("ocorrencia_id"):
            a = grupo.iloc[0]
            g = pontos[(pontos["veiculo_id"] == a["veiculo_id"]) &
                       pontos["ts"].between(grupo["ts_inicio"].min() - pd.Timedelta(minutes=5),
                                            grupo["ts_alerta"].max() + pd.Timedelta(minutes=30))].sort_values("ts")
            for gt in _trechos_com_sinal(g):
                folium.PolyLine(gt[["lat_suave", "lon_suave"]].to_numpy(), color="#c0392b", weight=3,
                                tooltip=f"ocorrência {oc} · {_tipos(grupo)}").add_to(tr)
        grupos.append(tr)

    if alertas is not None and len(alertas):
        sg = folium.FeatureGroup(name=C_ALERTAS)
        for oc, grupo in alertas.groupby("ocorrencia_id"):
            a = grupo.sort_values("ts_inicio").iloc[0]
            # mesma regra da fila da central: madrugada ou duas evidências diferentes = alta
            alta = (grupo["prioridade"] == "alta").any() or grupo["tipo"].nunique() >= 2
            folium.Marker([a["lat"], a["lon"]], icon=folium.Icon(color="red" if alta else "orange",
                                                                 icon="exclamation-sign"),
                          tooltip=f"ocorrência {oc} · {_tipos(grupo)}"
                                  f"<br>{a['ts_inicio'].tz_convert('America/Sao_Paulo'):%d/%m %H:%M} (horário de Brasília)"
                                  f"<br>prioridade {'alta' if alta else 'média'}").add_to(sg)
        # o tracejado é só de quem perdeu o sinal (no guincho o rastreador continua transmitindo), uma
        # linha por lacuna: silêncio e reaparecimento são dois alertas da mesma lacuna
        lacunas = alertas[alertas["tipo"].isin(["silencio_em_movimento", "reaparecimento_distante"])]
        lacunas = lacunas.dropna(subset=["lat_ultimo", "lon_ultimo"])     # sinal que ainda não voltou
        for _, a in lacunas.drop_duplicates(["veiculo_id", "ts_inicio"]).iterrows():
            folium.PolyLine([[a["lat"], a["lon"]], [a["lat_ultimo"], a["lon_ultimo"]]], color="#c0392b",
                            weight=2, dash_array="6", tooltip=f"sem sinal: reapareceu a {_br(a['deslocamento_m'], 0)} m de onde sumiu").add_to(sg)
        grupos.append(sg)

    if gab is not None:
        gb = folium.FeatureGroup(name=C_GABARITO, show=False)
        for _, h in gab["hotspots"].iterrows():
            folium.Circle([h["lat"], h["lon"]], radius=250, color="#000", weight=2, fill=False,
                          tooltip="cruzamento perigoso simulado (o modelo deveria achar este ponto)").add_to(gb)
        grupos.append(gb)
    if cercas is not None and len(cercas):
        cf = folium.FeatureGroup(name=C_CERCAS, show=True)
        cer = cercas.to_crs("EPSG:4326").assign(horas=lambda d: d["horas_paradas"].map(lambda h: f"{_br(h)} h"))
        folium.GeoJson(cer[["veiculo_id", "horas", "geometry"]].to_json(),
                       style_function=lambda _: {"color": "#6c3483", "weight": 2, "fillOpacity": 0.08},
                       tooltip=folium.GeoJsonTooltip(["veiculo_id", "horas"],
                                                     aliases=["cerca da base do veículo", "tempo parado no local"])).add_to(cf)
        if alertas_cerca is not None:
            for _, a in alertas_cerca.iterrows():
                folium.Marker([a["lat"], a["lon"]], icon=folium.Icon(color="purple", icon="log-out"),
                              tooltip=f"saída da base de madrugada: veículo {a['veiculo_id']}, "
                                      f"{a['ts_alerta'].tz_convert('America/Sao_Paulo'):%d/%m %H:%M} (horário de Brasília)").add_to(cf)
        grupos.append(cf)
    _legenda(m, escala)
    ordem = [C_ZONAS, C_VEL, C_ALERTAS, C_TRAJ, C_CERCAS, C_ANOM, C_FREADAS, C_DBSCAN, C_DESCARTE, C_GABARITO]
    for g in sorted(grupos, key=lambda g: ordem.index(g.layer_name)):
        g.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    # o Leaflet desenha por cima a camada ligada por último; os hexágonos voltam sempre para o fundo,
    # para não cobrir trajetos e pontos; a faixa das viagens anômalas fica logo acima deles
    m.get_root().script.add_child(folium.Element(
        f"window.addEventListener('load', function() {{ {m.get_name()}.on('overlayadd', function() {{ "
        f"{an.get_name()}.bringToBack(); {vc.get_name()}.bringToBack(); {camada.get_name()}.bringToBack(); "
        f"}}); "
        f"{m.get_name()}.getPane('overlayPane').style.mixBlendMode = 'multiply'; "
        # controles antes do mapa na ordem do Tab: senão são centenas de hexágonos até o painel
        f"var c = {m.get_name()}.getContainer(); "
        f"c.insertBefore(c.querySelector('.leaflet-control-container'), c.firstChild); }});"))
    la, lo = p["lat_suave"], p["lon_suave"]
    m.fit_bounds([[la.quantile(0.01), lo.quantile(0.01)], [la.quantile(0.99), lo.quantile(0.99)]])
    # o folium não preenche idioma nem título e bloqueia o zoom por pinça no celular
    html = m.get_root().render()
    for antes, depois in [("<html>", '<html lang="pt-BR">'),
                          ("<head>", "<head>\n    <title>Mapa de risco da frota simulada no Ipiranga</title>"),
                          ("maximum-scale=1.0, user-scalable=no", "")]:
        html = html.replace(antes, depois, 1)
    Path(destino).write_text(html, encoding="utf-8")
    return destino


def _trechos_com_sinal(g, gap_s=30, salto_m=150):
    """Quebra um trajeto onde o sinal some (bloqueador, túnel) ou o ponto salta.

    Sem isso a linha liga em reta o ponto onde o veículo sumiu ao ponto onde reapareceu,
    cruzando quarteirões por onde ele não passou.
    """
    g = g.sort_values("ts")
    la, lo = np.radians(g["lat_suave"].to_numpy()), np.radians(g["lon_suave"].to_numpy())
    d = np.r_[0, np.hypot(np.diff(la), np.diff(lo) * np.cos(la[1:])) * 6_371_000]
    dt = g["ts"].diff().dt.total_seconds().fillna(0).to_numpy()
    trecho = np.cumsum((dt > gap_s) | (d > salto_m))
    return [gt for _, gt in g.groupby(trecho) if len(gt) > 1]


def _legenda(m, escala):
    """Legenda no canto inferior esquerdo, longe do controle de camadas (direita).

    Cada bloco aparece só com a sua camada ligada. O título recolhe e abre a legenda.
    """
    def ponto(cor, r=5):
        return (f'<svg width="18" height="12"><circle cx="9" cy="6" r="{r}" fill="{cor}" '
                f'fill-opacity=".8" stroke="{cor}"/></svg>')

    def linha(cor, traco="", largura=3, opac=1):
        return (f'<svg width="22" height="12"><line x1="1" y1="6" x2="21" y2="6" stroke="{cor}" '
                f'stroke-width="{largura}" stroke-dasharray="{traco}" stroke-opacity="{opac}"/></svg>')

    def area(cor, opac=.65, borda="none"):
        return (f'<span style="display:inline-block;width:16px;height:11px;background:{cor};'
                f'opacity:{opac};border:{borda};vertical-align:-1px"></span>')

    def pino(cor):
        return (f'<span style="display:inline-block;width:11px;height:11px;border-radius:50% 50% 50% 0;'
                f'transform:rotate(-45deg);background:{cor};margin:0 4px 0 3px"></span>')

    def titulo(txt):
        return f'<b style="display:inline-block;margin-top:6px">{txt}</b>'

    gradiente = ", ".join(ESCALA_EXCESSO)
    # (camada, linhas). Os três blocos de roubo ficam juntos: pinos, trajeto com sinal, trecho sem sinal.
    blocos = [
        (C_ZONAS, [
            titulo("Zonas de risco") + '<br><span style="color:#555">eventos bruscos a cada 100 km, '
            'em hexágonos H3 de resolução 9</span>',
            f"{area(CORES['alto'])} alto: os 5% de maior taxa",
            f"{area(CORES['medio'])} médio: entre os 5% e os 20% de maior taxa",
            f"{area(CORES['baixo'], .3)} baixo",
            '<span style="color:#555">Percentuais entre os hexágonos publicados. Sem cor: poucos dados '
            '(menos de 5 km ou de 3 veículos), não é sinal de baixo risco.</span>']),
        (C_VEL, [
            titulo("Velocidade acima do limite") + '<br><span style="color:#555">% dos registros mais de 10% '
            'acima do limite da via, em hexágonos H3 de resolução 10</span>',
            f'<span style="display:inline-block;width:150px;height:10px;background:linear-gradient(to right, {gradiente})"></span>',
            f'<span style="display:inline-block;width:150px;font-size:10px">0%<span style="float:right">'
            f'{escala.vmax:.0f}% ou mais</span></span>']),
        (C_ALERTAS, [titulo("Roubo e furto"),
                     f"{pino('#d63e2a')} prioridade alta (de madrugada ou com dois indícios)",
                     f"{pino('#f69730')} prioridade média"]),
        (C_TRAJ, [f"{linha('#c0392b')} trajeto com sinal (de 5 min antes a 30 min depois)"]),
        (C_ALERTAS, [f"{linha('#c0392b', '6', 2)} sem sinal: linha reta entre onde o veículo sumiu e onde reapareceu"]),
        (C_CERCAS, [
            titulo("Bases"),
            f"{area('rgba(108,52,131,.12)', 1, '2px solid #6c3483')} cerca da base (área de parada + 150 m)",
            f"{pino('#d252b9')} saída da base de madrugada"]),
        (C_ANOM, [titulo("Outras camadas"), f"{linha(COR_ANOMALA, largura=7, opac=.45)} viagem anômala (Isolation Forest)"]),
        (C_FREADAS, [f"{ponto('#8e44ad', 3)} freada brusca"]),
        (C_DBSCAN, [f"{ponto('#1f77b4')}{ponto('#2ca02c')} ponto crítico (DBSCAN; as cores se repetem, o número do grupo está na dica)"]),
        (C_DESCARTE, [f"{ponto('#7f8c8d', 2)} ponto descartado (salto de GPS ou sinal fraco)"]),
        (C_GABARITO, [
            '<span style="display:inline-block;width:11px;height:11px;border:2px solid #000;border-radius:50%;'
            'margin:0 4px 0 2px;vertical-align:-2px"></span> cruzamento perigoso simulado (raio de 250 m)']),
    ]
    html = ['<div id="legenda-mapa" style="position:fixed;bottom:24px;left:10px;z-index:9999;background:white;'
            'padding:6px 10px;border-radius:4px;box-shadow:0 1px 4px rgba(0,0,0,.3);font:11px/1.45 sans-serif;'
            'width:285px;max-height:calc(100vh - 120px);overflow-y:auto">',
            '<button type="button" id="legenda-topo" aria-expanded="true" aria-controls="legenda-corpo" '
            'style="cursor:pointer;font:bold 12px sans-serif;width:100%;text-align:left;border:0;padding:0;'
            'background:none;color:inherit">Legenda <span id="legenda-seta" style="float:right">▾</span></button>',
            '<div id="legenda-corpo">',
            '<div style="color:#555">Frota simulada nas ruas reais do Ipiranga: cada viagem segue a rota '
            'mais rápida no grafo viário do OpenStreetMap. Com dados reais, trajetos, bases e alertas '
            'seriam de uso interno.</div>']
    for nome, linhas in blocos:
        html.append(f'<div class="leg-bloco" data-camada="{nome}">' + "<br>".join(linhas) + "</div>")
    html.append('<div id="legenda-vazia" style="color:#555;margin-top:6px">Ligue uma camada no painel à direita para ver a legenda dela.</div>')
    html.append("</div></div>")
    m.get_root().html.add_child(folium.Element("".join(html)))
    # mostra só os blocos das camadas ligadas (lê as caixas marcadas no controle de camadas)
    js = """
    (function() {
      function atualiza() {
        var ligadas = {};
        document.querySelectorAll('.leaflet-control-layers-overlays label').forEach(function(lb) {
          var caixa = lb.querySelector('input');
          if (caixa && caixa.checked) ligadas[lb.textContent.trim()] = true;
        });
        var algum = false;
        document.querySelectorAll('#legenda-mapa .leg-bloco').forEach(function(b) {
          var on = !!ligadas[b.dataset.camada];
          b.style.display = on ? '' : 'none';
          algum = algum || on;
        });
        document.getElementById('legenda-vazia').style.display = algum ? 'none' : '';
      }
      window.addEventListener('load', function() {
        // título do painel de camadas e textos dos botões de zoom em português
        var lista = document.querySelector('.leaflet-control-layers-list');
        if (lista && !document.getElementById('titulo-camadas')) {
          var t = document.createElement('div');
          t.id = 'titulo-camadas';
          t.textContent = 'Camadas do mapa';
          t.style.cssText = 'font-weight:bold;font-size:13px;margin:0 0 4px 2px';
          lista.insertBefore(t, lista.firstChild);
        }
        var zi = document.querySelector('.leaflet-control-zoom-in'), zo = document.querySelector('.leaflet-control-zoom-out');
        if (zi) { zi.title = 'Aproximar'; zi.setAttribute('aria-label', 'Aproximar'); }
        if (zo) { zo.title = 'Afastar'; zo.setAttribute('aria-label', 'Afastar'); }
        atualiza();
        document.addEventListener('change', function(e) {
          if (e.target.closest && e.target.closest('.leaflet-control-layers')) setTimeout(atualiza, 0);
        });
        document.getElementById('legenda-topo').addEventListener('click', function() {
          var corpo = document.getElementById('legenda-corpo');
          var aberta = corpo.style.display !== 'none';
          corpo.style.display = aberta ? 'none' : '';
          document.getElementById('legenda-seta').textContent = aberta ? '▸' : '▾';
          this.setAttribute('aria-expanded', String(!aberta));
        });
        // tela pequena: legenda e painel começam recolhidos, para o mapa aparecer
        if (window.innerWidth < 700) {
          var leg = document.getElementById('legenda-mapa');
          leg.style.bottom = '56px';
          leg.style.maxHeight = '40vh';
          leg.style.width = '240px';
          document.getElementById('legenda-topo').click();
          if (lista && t) {
            t.setAttribute('role', 'button');
            t.tabIndex = 0;
            t.style.cursor = 'pointer';
            var alternaPainel = function() {
              var some = t.getAttribute('aria-expanded') !== 'false';
              Array.prototype.forEach.call(lista.children, function(f) { if (f !== t) f.style.display = some ? 'none' : ''; });
              t.setAttribute('aria-expanded', String(!some));
              t.textContent = 'Camadas do mapa ' + (some ? '▸' : '▾');
            };
            t.addEventListener('click', alternaPainel);
            t.addEventListener('keydown', function(e) {
              if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); alternaPainel(); }
            });
            alternaPainel();
          }
        }
      });
    })();
    """
    m.get_root().script.add_child(folium.Element(js))


def fig_limpeza(silver_pts, descartados, destino):
    """Antes x depois num trecho em movimento que teve um salto."""
    saltos = descartados[descartados["motivo_descarte"] == "salto"]
    alvo, janela = None, None
    for _, sj in saltos.iterrows():
        w = silver_pts[(silver_pts["veiculo_id"] == sj["veiculo_id"]) &
                       silver_pts["ts"].between(sj["ts"] - pd.Timedelta(seconds=40),
                                                sj["ts"] + pd.Timedelta(seconds=40))]
        if len(w) > 20 and w["velocidade_kmh"].min() > 25:
            alvo, janela = sj, w
            break
    if alvo is None:
        return
    from .geo import latlon_para_metros
    lat0, lon0 = janela["lat"].iloc[0], janela["lon"].iloc[0]
    x, y = latlon_para_metros(janela["lat"], janela["lon"], lat0, lon0)
    xs, ys = latlon_para_metros(janela["lat_suave"], janela["lon_suave"], lat0, lon0)
    xa, ya = latlon_para_metros(alvo["lat"], alvo["lon"], lat0, lon0)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    ax[0].plot(x, y, ".-", color="#7f8c8d", lw=0.8, ms=4, label="pontos válidos")
    ax[0].plot(xa, ya, "x", color="#c0392b", ms=12, mew=3,
               label=f"salto descartado\n({haversine_txt(xa, ya, x, y)})")
    ax[0].set_title("Bruto: um ponto 'teletransportado'")
    ax[0].legend(loc="upper right")
    ax[1].plot(x, y, "o", color="#bdc3c7", ms=4, label="válido (bruto)")
    ax[1].plot(xs, ys, "-", color="#2471a3", lw=2, label="suavizado (Kalman + RTS)")
    ax[1].set_aspect("equal", adjustable="datalim")
    ax[1].set_title("Depois: trajeto limpo (zoom, em metros)")
    ax[1].legend(loc="best")
    for a in ax:
        a.set_xlabel("leste (m)"); a.set_ylabel("norte (m)")
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(destino, dpi=150); plt.close(fig)


def haversine_txt(xa, ya, x, y):
    d = float(np.min(np.hypot(np.asarray(x) - xa, np.asarray(y) - ya)))
    return f"{d / 1000:.1f} km fora do trajeto"


def fig_freada(p, ev, destino):
    f = ev[ev["tipo"] == "freada_brusca"]
    if f.empty:
        return
    e = f.iloc[len(f) // 2]
    g = p[p["viagem_id"] == e["viagem_id"]].sort_values("ts")
    g = g[g["ts"].between(e["ts"] - pd.Timedelta(seconds=60), e["ts"] + pd.Timedelta(seconds=40))]
    seg = (g["ts"] - e["ts"]).dt.total_seconds()
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    ax[0].plot(seg, g["velocidade_kmh"], color="#2471a3", lw=2, label="velocidade")
    ax[0].plot(seg, g["limite_kmh"], color="#7f8c8d", ls="--", lw=1.2, label="limite da via")
    ax[0].set_ylabel("km/h"); ax[0].legend(loc="lower right")
    ax[1].plot(seg, g["acel_ms2"], color="#555", lw=1.5)
    ax[1].axhline(-3.5, color="#c0392b", ls=":", lw=1.2)
    ax[1].text(seg.min(), -3.3, "limiar −3,5 m/s²", color="#c0392b")
    ax[1].axvline(0, color="#c0392b", lw=0.8)
    ax[1].set_ylabel("m/s²"); ax[1].set_xlabel("segundos em relação ao evento")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_title("Frenagem brusca detectada: velocidade e aceleração derivadas do GPS")
    fig.tight_layout(); fig.savefig(destino, dpi=150); plt.close(fig)


def fig_score(score, gab, destino):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
    s = score.sort_values("score_risco")
    cores = s["faixa"].map({"baixo": "#27ae60", "moderado": "#e67e22", "alto": "#c0392b"}).astype(str)
    ax[0].barh(range(len(s)), s["score_risco"], color=cores)
    ax[0].set_yticks(range(len(s)), [m[:7] + "…" for m in s["motorista_id"]])
    for i, v in enumerate(s["score_risco"]):
        ax[0].text(v + 1, i, f"{v:.0f}", va="center", fontsize="small")
    ax[0].set_title("Score de risco por motorista (pseudonimizado)")
    ax[0].set_xlim(0, 105)
    if gab is not None:
        gm = gab["motoristas"].assign(motorista_id=lambda d: d["motorista_id"].map(lambda x: pseudonimizar(x, "D")))
        j = score.merge(gm[["motorista_id", "agressividade"]], on="motorista_id")
        ax[1].scatter(j["agressividade"], j["sub_comportamento"] * 100, color="#2471a3")
        rho = j[["agressividade", "sub_comportamento"]].corr(method="spearman").iloc[0, 1]
        ax[1].set_xlabel("agressividade real (gabarito da simulação)")
        ax[1].set_ylabel("subscore de comportamento")
        ax[1].set_title(f"Validação: Spearman = {rho:.2f}")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(destino, dpi=150); plt.close(fig)


def fig_zonas(zonas, destino):
    z = zonas[zonas["publicavel"]].head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(range(len(z)), z["taxa_eb_100km"], color=z["nivel"].map(CORES))
    ax.set_yticks(range(len(z)), z["h3"])
    ax.set_xlabel("eventos bruscos por 100 km (ajuste bayesiano)")
    ax.set_title("Top 15 hexágonos H3 por taxa de eventos")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(destino, dpi=150); plt.close(fig)


def fig_roubo(pontos, alertas, destino):
    """Linha do tempo de um caso de reboque: velocidade x ignição."""
    r = alertas[alertas["tipo"] == "movimento_sem_ignicao"]
    if r.empty:
        return
    a = r.iloc[0]
    g = pontos[(pontos["veiculo_id"] == a["veiculo_id"]) &
               pontos["ts"].between(a["ts_inicio"] - pd.Timedelta(minutes=20),
                                    a["ts_inicio"] + pd.Timedelta(minutes=25))].sort_values("ts")
    atraso_s = (a["ts_alerta"] - a["ts_inicio"]).total_seconds()
    hora = g["ts"].dt.tz_convert("America/Sao_Paulo")
    fig, ax = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(hora, g["velocidade_kmh"], color="#2471a3", lw=1.6)
    ax[0].axvline(a["ts_alerta"].tz_convert("America/Sao_Paulo"), color="#c0392b", lw=1.5)
    ax[0].text(a["ts_alerta"].tz_convert("America/Sao_Paulo"), g["velocidade_kmh"].max() * 0.85,
               f"alerta em {atraso_s:.0f} s  ", color="#c0392b", ha="right")
    ax[0].set_ylabel("km/h")
    ax[0].set_title("Caso simulado de furto por guincho (madrugada):\no veículo anda com a ignição desligada")
    ax[1].step(hora, g["ignicao"], where="post", color="#27ae60", lw=1.8)
    ax[1].set_yticks([0, 1], ["desligada", "ligada"]); ax[1].set_ylim(-0.2, 1.2)
    ax[1].set_ylabel("ignição")
    import matplotlib.dates as mdates
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=hora.dt.tz))
    for x_ in ax:
        x_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(destino, dpi=150); plt.close(fig)


def fig_dbscan(ev_db, ev_hdb, kdist, gab, destino):
    """k-distância (escolha do eps) + clusters DBSCAN x HDBSCAN lado a lado."""
    from .agrupamentos import EPS_M, MIN_AMOSTRAS
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
    ax[0].plot(kdist, color="#2471a3")
    ax[0].axhline(EPS_M, color="#c0392b", ls="--", lw=1)
    ax[0].text(0, EPS_M * 1.08, f"eps = {EPS_M:.0f} m", color="#c0392b")
    ax[0].set_title(f"Gráfico de k-distância (k = {MIN_AMOSTRAS})")
    ax[0].set_xlabel("eventos (ordenados)"); ax[0].set_ylabel("distância ao k-ésimo vizinho (m)")
    ax[0].set_ylim(0, min(np.percentile(kdist, 99) * 1.2, 2000))
    for a, e, titulo in [(ax[1], ev_db, "DBSCAN"), (ax[2], ev_hdb, "HDBSCAN")]:
        ruido = e[e["cluster"] < 0]
        a.scatter(ruido["lon"], ruido["lat"], s=4, color="#d5d8dc", label="ruído (evento isolado)")
        cl = e[e["cluster"] >= 0]
        a.scatter(cl["lon"], cl["lat"], s=10, c=cl["cluster"] % 10, cmap="tab10")
        if gab is not None:
            a.scatter(gab["hotspots"]["lon"], gab["hotspots"]["lat"], s=260, facecolors="none",
                      edgecolors="black", lw=1.5, label="cruzamentos perigosos (gabarito)")
        n = cl["cluster"].nunique()
        a.set_title(f"{titulo}: {n} pontos críticos\ncom {100 * len(cl) / max(len(e), 1):.0f}% dos eventos")
        a.set_xticks([]); a.set_yticks([])
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    # uma legenda só, embaixo: os dois mapas têm os mesmos itens
    fig.legend(*ax[1].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(destino, dpi=150); plt.close(fig)


def fig_mapa_h3(p, zonas, alertas, gab, destino):
    """Mapa estático das zonas H3 (para slides; o interativo fica no HTML)."""
    from matplotlib.patches import Polygon as Poly
    fig, ax = plt.subplots(figsize=(8, 7.2))
    amostra = p.iloc[::6]
    ax.scatter(amostra["lon_suave"], amostra["lat_suave"], s=0.3, color="#d5d8dc", zorder=1)
    for _, z in zonas[zonas["nivel"].isin(["alto", "medio"])].iterrows():
        borda = [(lon, lat) for lat, lon in h3.cell_to_boundary(z["h3"])]
        ax.add_patch(Poly(borda, closed=True, facecolor=CORES[z["nivel"]],
                          alpha=0.85 if z["nivel"] == "alto" else 0.55, edgecolor="none", zorder=2))
    if gab is not None:
        ax.scatter(gab["hotspots"]["lon"], gab["hotspots"]["lat"], s=500, facecolors="none",
                   edgecolors="black", lw=1.5, zorder=3, label="cruzamentos perigosos (gabarito)")
    if alertas is not None and len(alertas):
        a = alertas.drop_duplicates("ocorrencia_id")
        ax.scatter(a["lon"], a["lat"], marker="X", s=90, color="#1b2631", zorder=4,
                   label="início de ocorrência de segurança")
    from matplotlib.patches import Patch
    h, l = ax.get_legend_handles_labels()
    h += [Patch(color=CORES["alto"]), Patch(color=CORES["medio"], alpha=0.55)]
    l += ["hexágono H3 de risco alto (top 5%)", "risco médio (top 5-20%)"]
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False)
    ax.set_aspect(1 / np.cos(np.radians(p["lat_suave"].mean())))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout(); fig.savefig(destino, dpi=150); plt.close(fig)


def velocidade_por_hex(p, res=10):
    """Velocidade média em movimento e % de pontos acima do limite, por hexágono H3 res. 10 (~0,015 km²)."""
    mov = p[p["velocidade_kmh"] > 5].copy()
    mov["h3"] = [h3.latlng_to_cell(a, b, res) for a, b in zip(mov["lat_suave"], mov["lon_suave"])]
    g = mov.groupby("h3").agg(vel_media=("velocidade_kmh", "mean"), limite=("limite_kmh", "median"),
                              pct_excesso=("em_excesso", "mean"), pontos=("t", "size"),
                              veiculos=("veiculo_id", "nunique"))
    g = g[(g["pontos"] >= 20) & (g["veiculos"] >= 3)]
    g["pct_excesso"] *= 100
    return g.reset_index()


def fig_velocidade(p, destino):
    """Mapa de calor: % do tempo acima do limite por hexágono (e velocidade média)."""
    from matplotlib.collections import PolyCollection
    v = velocidade_por_hex(p)
    polys = [[(lon, lat) for lat, lon in h3.cell_to_boundary(c)] for c in v["h3"]]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.6))
    for a, col, cmap, titulo, rot in [
            (ax[0], "vel_media", "viridis", "Velocidade média em movimento", "km/h"),
            (ax[1], "pct_excesso", "YlOrRd", "% dos registros acima do limite da via + 10%", "%")]:
        pc = PolyCollection(polys, array=v[col].to_numpy(), cmap=cmap, edgecolors="none")
        a.add_collection(pc)
        a.autoscale_view()
        a.set_aspect(1 / np.cos(np.radians(p["lat_suave"].mean())))
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_title(titulo)
        cb = fig.colorbar(pc, ax=a, shrink=0.7, pad=0.01)
        cb.set_label(rot)
    fig.suptitle("Velocidade por via (hexágonos H3 res. 10, ~0,015 km²; mínimo de 3 veículos)")
    fig.tight_layout(); fig.savefig(destino, dpi=150); plt.close(fig)


def fig_trajetoria_roubo(pontos, alertas, destino):
    """Trajetória de um furto por guincho e de um roubo com bloqueador de sinal."""
    if alertas is None or alertas.empty:
        return
    casos = []
    for tipo in ["movimento_sem_ignicao", "silencio_em_movimento"]:
        a = alertas[(alertas["tipo"] == tipo) & (alertas["prioridade"] == "alta")]
        if len(a):
            casos.append((tipo, a.iloc[0]))
    if not casos:
        return
    fig, axs = plt.subplots(1, len(casos), figsize=(7 * len(casos), 6.4))
    axs = np.atleast_1d(axs)
    fundo = pontos.iloc[::8]
    for ax, (tipo, a) in zip(axs, casos):
        ax.scatter(fundo["lon_suave"], fundo["lat_suave"], s=0.2, color="#e5e8e8", zorder=1)
        oc = alertas[alertas["ocorrencia_id"] == a["ocorrencia_id"]]
        g = pontos[(pontos["veiculo_id"] == a["veiculo_id"]) &
                   pontos["ts"].between(oc["ts_inicio"].min() - pd.Timedelta(minutes=10),
                                        oc["ts_alerta"].max() + pd.Timedelta(minutes=40))].sort_values("ts")
        if tipo == "movimento_sem_ignicao":
            mov = g[g["ignicao"] == 0]
            ax.plot(mov["lon_suave"], mov["lat_suave"], "-", color="#c0392b", lw=2.2, zorder=3,
                    label="trajeto com ignição desligada (guincho)")
            titulo = "Furto por guincho: o veículo anda sem ignição"
        else:
            dt = g["t"].diff().to_numpy()
            k = int(np.nanargmax(dt))
            antes, depois = g.iloc[:k], g.iloc[k:]
            ax.plot(antes["lon_suave"], antes["lat_suave"], "-", color="#2471a3", lw=2.2, zorder=3,
                    label="último trecho transmitido")
            ax.plot(depois["lon_suave"], depois["lat_suave"], "-", color="#c0392b", lw=2.2, zorder=3,
                    label="trecho após o sinal voltar")
            ax.plot([antes["lon_suave"].iloc[-1], depois["lon_suave"].iloc[0]],
                    [antes["lat_suave"].iloc[-1], depois["lat_suave"].iloc[0]], "--", color="#7f8c8d",
                    lw=1.5, zorder=2, label=f"silêncio de {dt[k] / 60:.0f} min (bloqueador)")
            titulo = "Roubo com bloqueador: o rastreador some e reaparece longe"
        ax.scatter(g["lon_suave"].iloc[0], g["lat_suave"].iloc[0], s=120, marker="o", color="#1b2631",
                   zorder=4, label="local onde estava estacionado")
        ax.scatter(g["lon_suave"].iloc[-1], g["lat_suave"].iloc[-1], s=160, marker="X", color="#c0392b",
                   zorder=4, label="última posição (para a equipe de pronta-resposta)")
        hora = a["ts_inicio"].tz_convert("America/Sao_Paulo")
        ax.set_title(f"{titulo}\n{hora:%d/%m %H:%M}, prioridade {a['prioridade']}")
        ax.set_aspect(1 / np.cos(np.radians(pontos["lat_suave"].mean())))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    itens = {}                                            # uma legenda só, sem repetir os itens dos dois casos
    for ax in axs:
        for h, rotulo in zip(*ax.get_legend_handles_labels()):
            itens.setdefault(rotulo, h)
    fig.legend(itens.values(), itens.keys(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1)); fig.savefig(destino, dpi=150); plt.close(fig)


def fig_kalman(pontos, gab, destino, val=None):
    """Zoom numa curva: verdade x GPS bruto x mediana móvel x Kalman + RTS."""
    from .geo import latlon_para_metros
    g = gab["posicoes"].copy()
    g["veiculo_id"] = g["placa"].map(lambda x: pseudonimizar(x, "V"))
    g["ts"] = pd.to_datetime(g["ts"], utc=True)
    m = pontos.merge(g.drop(columns="placa"), on=["veiculo_id", "ts"]).sort_values(["veiculo_id", "t"])
    m = m[m["viagem_id"].notna()]
    # procura uma curva de 90° feita em velocidade (rumo muda > 60° em ~20 s, sem parar)
    alvo = None
    for vid, w in m.groupby("viagem_id"):
        d = w["direcao"].to_numpy()
        v = w["v_ms"].to_numpy()
        for i in range(10, len(w) - 10, 5):
            mud = abs(((d[i + 8] - d[i - 8]) + 180) % 360 - 180)
            if mud > 60 and v[i - 6:i + 6].min() > 3 and v[i - 6:i + 6].max() < 14:
                alvo = w.iloc[max(i - 12, 0):i + 12]
                break
        if alvo is not None:
            break
    if alvo is None:
        return
    lat0, lon0 = alvo["lat_verd"].iloc[0], alvo["lon_verd"].iloc[0]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    xv, yv = latlon_para_metros(alvo["lat_verd"], alvo["lon_verd"], lat0, lon0)
    ax.plot(xv, yv, "-", color="#111111", lw=6, alpha=0.18, label="trajeto verdadeiro")
    estilos = [("lat", "lon", "o", "#999999", "GPS bruto"),
               ("lat_mediana", "lon_mediana", "s-", "#e67e22", "mediana móvel"),
               ("lat_suave", "lon_suave", "^-", "#2471a3", "Kalman + RTS")]
    for a, b, mk, cor, nome in estilos:
        x, y = latlon_para_metros(alvo[a], alvo[b], lat0, lon0)
        if val:
            chave = {"GPS bruto": "bruto", "mediana móvel": "mediana_movel", "Kalman + RTS": "kalman_rts"}[nome]
            nome = f"{nome} (erro médio {val[chave]['rmse_m']:.1f} m na frota)"
        ax.plot(x, y, mk, color=cor, ms=5, lw=1.2, label=nome)
    vx, vy = np.diff(xv), np.diff(yv)                     # o canto = maior mudança de direção
    ang = np.abs(np.arctan2(vx[1:] * vy[:-1] - vy[1:] * vx[:-1], vx[1:] * vx[:-1] + vy[1:] * vy[:-1]))
    k = int(np.argmax(ang)) + 1
    cx, cy = xv[k], yv[k]                                 # zoom de 80 m em volta da curva
    ax.set_xlim(cx - 40, cx + 40); ax.set_ylim(cy - 40, cy + 40)
    ax.set_aspect("equal")
    ax.set_xlabel("leste (m)"); ax.set_ylabel("norte (m)")
    ax.set_title("Suavização do GPS numa curva: mediana x filtro de Kalman")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best")
    fig.tight_layout(); fig.savefig(destino, dpi=150); plt.close(fig)


def fig_cercas(pontos, cercas, alertas_cerca, destino):
    """Cercas das bases (GeoPandas) e as saídas de madrugada que dispararam alerta."""
    import geopandas as gpd
    if cercas is None or alertas_cerca is None or alertas_cerca.empty:
        return
    c = cercas.copy()
    c["centro"] = c.geometry.centroid
    bases = []                                            # agrupa cercas sobrepostas (mesmo pátio)
    for _, r in c.iterrows():
        for b in bases:
            if b["centro"].distance(r["centro"]) < 500:
                b["ids"].append(r["veiculo_id"]); break
        else:
            bases.append({"centro": r["centro"], "ids": [r["veiculo_id"]]})
    fig, axs = plt.subplots(1, len(bases), figsize=(5.2 * len(bases), 5.4))
    axs = np.atleast_1d(axs)
    pts = gpd.GeoDataFrame(pontos[["veiculo_id", "ts", "lat_suave", "lon_suave"]],
                           geometry=gpd.points_from_xy(pontos["lon_suave"], pontos["lat_suave"]),
                           crs="EPSG:4326").to_crs("EPSG:31983")
    al = gpd.GeoDataFrame(alertas_cerca, geometry=gpd.points_from_xy(alertas_cerca["lon"], alertas_cerca["lat"]),
                          crs="EPSG:4326").to_crs("EPSG:31983")
    for ax, b in zip(axs, bases):
        cx, cy = b["centro"].x, b["centro"].y
        c[c["veiculo_id"].isin(b["ids"])].plot(ax=ax, facecolor="#6c3483", alpha=0.12, edgecolor="#6c3483", lw=1.2)
        sub = al[al["veiculo_id"].isin(b["ids"])]
        for _, a in sub.iterrows():
            tr = pts[(pts["veiculo_id"] == a["veiculo_id"]) & pts["ts"].between(a["ts_alerta"] - pd.Timedelta(minutes=3),
                                                                                a["ts_alerta"] + pd.Timedelta(minutes=6))]
            ax.plot(tr.geometry.x, tr.geometry.y, "-", color="#c0392b", lw=1.3, alpha=0.8)
        ax.plot(sub.geometry.x, sub.geometry.y, "o", ms=8, mfc="white", mec="#c0392b", mew=2)
        ax.set_xlim(cx - 1500, cx + 1500); ax.set_ylim(cy - 1500, cy + 1500); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
        ax.set_title(f"Base com {len(b['ids'])} veículos: {len(sub)} saída{'' if len(sub) == 1 else 's'} de madrugada")
        ax.plot([cx + 700, cx + 1200], [cy - 1350, cy - 1350], color="#333", lw=2)
        ax.text(cx + 950, cy - 1300, "500 m", ha="center", fontsize="small")
    fig.suptitle("Cercas eletrônicas aprendidas das paradas (roxo) e saídas entre 0h e 5h (vermelho)")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(destino, dpi=150); plt.close(fig)


def gerar_tudo(p, ev, zonas, score, anom, descartados, gab=None, alertas=None, pontos=None,
               ev_db=None, ev_hdb=None, kdist=None, cercas=None, alertas_cerca=None, osm_pts=None,
               val_suavizacao=None):
    FIG.mkdir(parents=True, exist_ok=True)
    mapa_zonas(p, ev, zonas, anom, descartados, gab, alertas=alertas, ev_db=ev_db, pontos=pontos,
               cercas=cercas, alertas_cerca=alertas_cerca)
    if osm_pts is not None:
        from . import osm
        osm.figura_map_matching(osm.carregar_vias(), pd.read_parquet(osm_pts), FIG / "09_map_matching_osm.png")
    if pontos is not None:
        fig_cercas(pontos, cercas, alertas_cerca, FIG / "11_cercas_eletronicas.png")
    if gab is not None and "posicoes" in gab and pontos is not None:
        fig_kalman(pontos, gab, FIG / "10_kalman_curva.png", val_suavizacao)
    fig_mapa_h3(p, zonas, alertas, gab, FIG / "00_mapa_zonas_h3.png")
    fig_velocidade(p, FIG / "07_velocidade_por_via.png")
    if pontos is not None:
        fig_trajetoria_roubo(pontos, alertas, FIG / "08_trajetoria_roubo.png")
    if ev_db is not None:
        fig_dbscan(ev_db, ev_hdb, kdist, gab, FIG / "06_dbscan_hdbscan.png")
    if alertas is not None and pontos is not None:
        fig_roubo(pontos, alertas, FIG / "05_alerta_roubo.png")
    fig_limpeza(p, descartados, FIG / "01_limpeza_gps.png")
    fig_freada(p, ev, FIG / "02_frenagem_brusca.png")
    fig_zonas(zonas, FIG / "03_top_zonas_h3.png")
    fig_score(score, gab, FIG / "04_score_motoristas.png")
