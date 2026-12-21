# Telemetria veicular: do GPS bruto ao risco

Pipeline de ponta a ponta em Python para dados de rastreadores veiculares: limpa o ruído do GPS,
reconstrói viagens e paradas, mede o comportamento ao volante, mapeia zonas de risco em hexágonos
H3, encontra pontos críticos com DBSCAN/HDBSCAN, gera um score de risco por motorista e dispara
alertas de possível roubo ou furto (guincho e bloqueador de sinal). Tudo validado contra um gabarito.

```
API do rastreador ─► raw (CSV.gz) ─► bronze (Parquet) ─► silver (pontos limpos) ─► gold ─► API / mapa / SQL
                                      tipagem, contrato,   filtros de ruído,         viagens, eventos, H3,
                                      pseudonimização      viagens e paradas         clusters, score, alertas
```

## Resultados em 30 segundos

Frota simulada de 15 veículos em São Paulo, 10 dias, ~309 mil pontos de GPS (a cada 2 s em movimento).
Como a simulação tem gabarito, cada etapa foi medida:

| Etapa | Resultado medido |
|---|---|
| Filtro de saltos de GPS (multipercurso) | precisão 99,7%, recall 97,8% |
| Viagens reconstruídas (stay points) | 786 de 788, precisão 99%, recall 98,7% |
| Frenagens bruscas (só GPS, 2 s) | precisão 96%, recall 64% (limite físico da amostragem, ver abaixo) |
| Arrancadas bruscas | precisão 98,8%, recall 83% |
| Cruzamentos perigosos (4 no gabarito) | os 4 nas 4 primeiras posições do ranking H3, entre 381 hexágonos; os 4 também achados pelo DBSCAN |
| Score de risco x agressividade real | correlação de Spearman 0,95 |
| Roubos simulados (3 por guincho, 3 com bloqueador) | 6 de 6 detectados; guincho em ~10 s; bloqueador em 4 min (watchdog); 4 ocorrências falsas de 10 |
| Uso indevido de madrugada (8 viagens) | 4 marcadas pelo Isolation Forest; as 8 entre as 38 mais suspeitas de 786 |

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

python -m telemetria.pipeline      # simula, processa, valida e gera o relatório (~30 s)
python -m pytest -q                # 19 testes
python -m telemetria.consultas     # consultas SQL (DuckDB) direto nos Parquet
uvicorn telemetria.api:app         # API em http://127.0.0.1:8000/docs
```

Com Docker: `docker build -t telemetria . && docker run -p 8000:8000 telemetria`.

Saídas: `relatorio/mapa_zonas_risco.html` (mapa interativo com camadas), `relatorio/figuras/`,
`relatorio/resultado.json` (todas as métricas) e as tabelas em `data/gold/`.

## O que cada etapa faz e por quê

**1. Ingestão (`ingestao.py`).** Lê os arquivos do rastreador, valida um contrato de dados (colunas,
tipos, faixas) e manda o que quebra o contrato para quarentena, em vez de derrubar o pipeline.
Placa e matrícula viram pseudônimos (HMAC-SHA256 com chave secreta) já na bronze. Grava Parquet
particionado por data, com arquivo de origem e hora de ingestão (linhagem).

**2. Limpeza (`limpeza.py`).** Regras em ordem, cada ponto recebe o primeiro motivo de descarte:
duplicado; fora da área ou (0,0); HDOP > 5; e salto, quando a velocidade implícita até o ponto
anterior **e** até o próximo passa de 180 km/h (ponto isolado longe dos vizinhos). Depois, filtro de
mediana móvel para tirar o tremido sem arredondar as curvas como a média faria. Kalman seria o passo
seguinte quando houver acelerômetro para fundir com o GPS.

**3. Viagens e paradas (`viagens.py`).** Detecção de *stay points* (Li et al., 2008): parada é ficar
num raio de 120 m por pelo menos 5 min. Semáforo e trânsito não viram parada. Lacuna de sinal maior
que 30 min encerra a viagem. A ignição não entra na regra (nem todo rastreador envia) e serve de conferência.

**4. Eventos (`eventos.py`).** Aceleração derivada da velocidade do GPS. Frenagem brusca abaixo de
−3,5 m/s², arrancada acima de +3,2 m/s², ambas acima de 20 km/h. Excesso de velocidade: mais de 10%
acima do limite por pelo menos 6 s. O limite vem de um *map matching* simplificado (via mais próxima,
desempatada pelo rumo do GPS perto de cruzamentos).

**5. Zonas de risco H3 (`zonas.py`).** Hexágonos de resolução 9 (~0,1 km²). Taxa = eventos por 100 km
rodados dentro do hexágono. Hexágono com pouca quilometragem tem taxa alta por acaso, então a taxa é
ajustada por **bayesiano empírico** (Poisson-Gama), a mesma ideia da credibilidade atuarial: quem tem
pouca exposição é puxado para a média. Só são publicados hexágonos com ≥ 5 km e ≥ 3 veículos distintos.

**6. Pontos críticos por densidade (`agrupamentos.py`).** DBSCAN com métrica haversine sobre os eventos
bruscos (eps = 120 m, escolhido no joelho do gráfico de k-distância) e HDBSCAN para comparação.
O H3 diz *qual a taxa de cada pedaço fixo do mapa*; o DBSCAN diz *onde os eventos se amontoam*, com o
formato real, mesmo se um cruzamento cair na borda de dois hexágonos.
Achado: o DBSCAN deu 7 pontos críticos compactos e achou os 4 cruzamentos do gabarito; o HDBSCAN deu
22 clusters e "escorreu" ao longo das avenidas, porque eventos em via formam estruturas lineares de
densidade variável. Para pontos críticos pontuais, DBSCAN com eps calibrado foi melhor aqui.
DBSCAN também agrupa as **paradas** em locais habituais (depósitos, clientes) para achar paradas fora do padrão.

**7. Viagens anômalas (`anomalias.py`).** Isolation Forest (não supervisionado) com atributos da
viagem e com o quanto o horário foge do padrão **daquele** motorista. Cada viagem marcada leva o
atributo que mais pesou, para o analista entender o porquê. Limite honesto: uso indevido às 2h de um
motorista do turno da noite não parece estranho para o modelo; aí entra regra de negócio (janela de
operação, cerca eletrônica).

**8. Score de risco (`score.py`).** 75% comportamento (frenagens e arrancadas por 100 km, % do tempo
acima do limite) e 25% exposição (% de km à noite, % de km em zonas de risco). Cada indicador vira
percentil dentro da frota; as taxas passam por encolhimento bayesiano antes. Saída de 0 a 100, faixa
(baixo/moderado/alto) e confiabilidade pela quilometragem.

**9. Alertas de segurança (`seguranca.py`).** Para a central de monitoramento:
movimento com ignição desligada (guincho/prancha); silêncio em movimento (rastreador que estava andando
e para de transmitir por 200 s: possível bloqueador de sinal); reaparecimento a mais de 1 km de onde
sumiu. Alertas do mesmo veículo a menos de 30 min viram uma ocorrência só, com prioridade maior de
madrugada ou com mais de uma evidência.

**10. Mapas.** Mapa interativo folium (`relatorio/mapa_zonas_risco.html`) com camadas: zonas H3,
velocidade por via (% acima do limite em H3 res. 10), frenagens, pontos críticos DBSCAN, trajetórias
dos alertas de roubo, viagens anômalas, saltos descartados e o gabarito. Versões estáticas em
`relatorio/figuras/` (zonas, velocidade por via, DBSCAN x HDBSCAN, trajetória de guincho e de bloqueador).

**11. Entrega.** API FastAPI lendo a gold com DuckDB (`/motoristas`, `/zonas-risco` em GeoJSON,
`/risco-local?lat=&lon=`, `/viagens/anomalas`, `/seguranca/ocorrencias`), consultas SQL em
`sql/consultas_duckdb.sql` e mapa folium com camadas.

## Limitações (e o que eu faria com dados reais)

- **Dados simulados.** Ambiente sem acesso ao OpenStreetMap; a malha é uma grade com vias de 40, 60 e
  90 km/h. O simulador gera o gabarito que permite medir cada etapa. Em produção: map matching com
  OSRM ou Valhalla sobre o grafo do OSM, com limite real de cada via.
- **Frenagem só por GPS a cada 2 s perde ~1/3 dos eventos curtos.** Rastreadores com acelerômetro
  (10–100 Hz) resolvem; o pipeline aceita o evento vindo do dispositivo.
- **O score precisa ser validado contra sinistros reais** (frequência e severidade), não só contra o
  gabarito. Próximo passo: GLM Poisson/Tweedie de frequência de sinistro com os indicadores como variáveis.
- **Alertas de roubo** em dados reais terão mais falso positivo (garagem subterrânea, área de sombra).
  O ajuste do watchdog e do deslocamento mínimo deve ser feito com o histórico de ocorrências confirmadas.
- **Escala.** Pandas aqui; para centenas de milhares de veículos transmitindo, o mesmo desenho vai para
  processamento por partição (data/veículo) em Spark ou Polars, e o armazenamento analítico para
  ClickHouse ou DuckDB/Parquet particionado. Alertas de segurança iriam para streaming.

## Privacidade (LGPD)

- Pseudonimização na entrada; a tabela de-para fica fora do data lake (`data/cofre/`, fora do Git).
- Minimização: a gold não guarda placa nem nome; mapas públicos só com dados agregados em H3.
- k-anonimato nas zonas: hexágono só é publicado com pelo menos 3 veículos distintos.
- Localização de paradas recorrentes pode revelar endereço residencial: não sai da camada restrita.
- Finalidade e retenção devem ser definidas com o jurídico (ex.: pontos brutos por N meses, agregados por mais tempo).

## Estrutura

```
telemetria/      simulador, ingestao, limpeza, viagens, eventos, zonas, agrupamentos,
                 anomalias, score, seguranca, avaliacao, mapas, api, pipeline, config
sql/             consultas DuckDB
tests/           19 testes (unidade + ponta a ponta + API)
relatorio/       mapa, figuras e métricas geradas
data/gold/       tabelas finais (Parquet)
```

Todos os limiares de negócio ficam em `telemetria/config.py`, num lugar só, para serem discutidos e versionados.
