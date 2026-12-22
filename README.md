# Telemetria veicular: do GPS bruto ao risco

Pipeline de ponta a ponta em Python para dados de rastreadores veiculares: extrai os dados da API do
rastreador, limpa o ruído do GPS (regras + filtro de Kalman), reconstrói viagens e paradas, casa o
trajeto com as vias (map matching por HMM, inclusive nas ruas reais do OpenStreetMap), mede o
comportamento ao volante, mapeia zonas de risco em hexágonos H3, encontra pontos críticos com
DBSCAN/HDBSCAN, gera um score de risco por motorista (com o método de validação por GLMs de sinistro
testado numa carteira sintética) e dispara alertas de possível roubo ou furto (guincho, bloqueador de
sinal e saída da cerca eletrônica de madrugada). Tudo validado contra um gabarito.

```
API do rastreador ─► raw (CSV.gz) ─► bronze (Parquet) ─► silver (pontos limpos) ─► gold ─► API / mapa / SQL / ClickHouse
 paginação, retry,     incremental,     contrato, tipos,     ruído, Kalman, viagens,    eventos, H3, DBSCAN, score,
 marca d'água          idempotente      pseudonimização      paradas, map matching      alertas, cercas (GeoPackage)
```

## Resultados em 30 segundos

Frota simulada de 15 veículos em São Paulo, 10 dias, ~309 mil pontos de GPS (a cada 2 s em movimento).
Como a simulação tem gabarito, cada etapa foi medida:

| Etapa | Resultado medido |
|---|---|
| Filtro de saltos de GPS (multipercurso) | precisão 99,9%, recall 97,8% |
| Suavização do GPS (erro em relação à posição real) | bruto 5,2 m → mediana móvel 3,9 m → **Kalman + RTS 2,7 m** (p95: 9,3 → 4,0 m) |
| Viagens reconstruídas (stay points) | 784 de 788, precisão 99%, recall 98,7% |
| Frenagens bruscas (só GPS, 2 s) | precisão 100%, recall 77% (era 64%: frenagem dividida entre duas amostras, ver etapa 6) |
| Arrancadas bruscas | precisão 99%, recall 83% |
| Map matching nas **ruas reais do Ipiranga (OSM)** | limite de velocidade certo: 93% → **98%** (GPS bom) e 80% → **88%** (GPS ruim, 15 m), via mais próxima → HMM |
| Cruzamentos perigosos (4 no gabarito) | os 4 entre as 5 primeiras posições do ranking H3 (entre 381 hexágonos); os 4 também achados pelo DBSCAN e pelo HDBSCAN |
| Pontos críticos: DBSCAN x HDBSCAN | DBSCAN: 7 pontos compactos, os 4 cruzamentos nas posições 1 a 4; HDBSCAN: 29 clusters, os 4 cruzamentos nas posições 1, 2, 9 e 14 |
| Score de risco x agressividade real | correlação de Spearman 0,92 |
| Roubos simulados (3 por guincho, 3 com bloqueador) | 6 de 6 detectados pelas regras de sinal; guincho em ~10 s; bloqueador em 4 min |
| Cerca eletrônica da base (saída entre 0h e 5h) | 6 de 6 roubos e 4 de 4 usos indevidos, **nenhum alarme falso** |
| Uso indevido de madrugada (8 viagens) | 5 marcadas pelo Isolation Forest; as 8 entre as 31 mais suspeitas de 784 |
| Sinistros: GLM Poisson numa carteira sintética de 20 mil veículos-ano (nenhum sinistro real) | efeitos recuperados (freadas: razão de taxas 1,41 por desvio-padrão, verdade 1,35; elasticidade da km 0,67, verdade 0,70); no cenário desenhado parecido com os pesos do score, score e GLM empatam perto do Gini possível (96% ± 3 e 96% ± 3 em 10 sementes); quando a verdade discorda dos pesos, o score cai para 70% ± 11 e o GLM fica em 93% ± 4 |

Para explorar esses resultados com gráficos e tabelas, veja o notebook de análise exploratória
[`notebooks/01_eda_resultados.ipynb`](notebooks/01_eda_resultados.ipynb), que o GitHub mostra já executado.

## Tecnologias x onde estão no código

| Tema | Onde |
|---|---|
| Python, POO, testes | `telemetria/` (dataclasses `Limiares`, `Malha`, `Motorista`), `tests/` com **36 testes** (pytest) |
| APIs | extração com retry/backoff em `extracao.py` contra a API do fornecedor (`fonte_api.py`); API de consumo em `api.py` (FastAPI) |
| ETL e camadas | raw → bronze → silver → gold (`ingestao.py`, `limpeza.py`, `viagens.py`, `eventos.py`, ...), carga **incremental** e idempotente |
| Parquet | bronze particionada por data; silver e gold em Parquet; leitura com DuckDB e ClickHouse |
| Filtros de ruído de GPS | regras (`limpeza.py`) + **filtro de Kalman com suavizador RTS** (`kalman.py`) |
| Viagens, paradas, distâncias, velocidades | stay points (`viagens.py`), haversine e velocidade implícita (`geo.py`) |
| Map matching / OSM / OSRM / Valhalla | HMM + Viterbi na grade (`malha.py`) e no **grafo real do OpenStreetMap** (`osm.py`, GeoPandas + networkx); cliente OSRM `/match` (`osrm.py`), cliente Valhalla `/trace_attributes` com limite de velocidade por trecho (`valhalla.py`), os dois no `docker-compose.yml` |
| H3 / S2 / Geohash | zonas H3 com bayesiano empírico (`zonas.py`); comparação **H3 x S2 x Geohash** (`grades.py`) |
| GeoPandas / Shapely | vias do OSM como GeoDataFrame em SIRGAS 2000 / UTM 23S, **cercas eletrônicas** com `sjoin` e buffers, STRtree, exportação **GeoPackage/GeoJSON** (`cercas.py`, `osm.py`) |
| Mapas de eventos e zonas de risco | `mapas.py`: mapa folium com camadas + 13 figuras |
| Anomalias | Isolation Forest (`anomalias.py`), alertas de roubo (`seguranca.py`), cercas (`cercas.py`) |
| DBSCAN / HDBSCAN | pontos críticos com os dois algoritmos e comparação entre eles; locais habituais de parada (`agrupamentos.py`, `anomalias.py`) |
| Análise exploratória | notebook Jupyter com DuckDB, pandas e matplotlib (`notebooks/01_eda_resultados.ipynb`) |
| Scores de risco | `score.py` (comportamento + exposição, com encolhimento bayesiano) |
| GLM / atuária | frequência Poisson, severidade Gama e prêmio puro Tweedie, Gini e lift por decil (`sinistros.py`, scikit-learn) |
| DuckDB | `sql/consultas_duckdb.sql`, `api.py` |
| ClickHouse | `clickhouse/schema.sql` (MergeTree, partição mensal, `geoToH3` materializado, materialized view com `AggregatingMergeTree`, TTL) e `clickhouse/consultas.sql`, testados com **chdb** |
| Docker | `Dockerfile` e `docker-compose.yml` (API, API do fornecedor, ClickHouse, OSRM, Valhalla) |
| Orquestração e CI | DAG do Airflow (`orquestracao/dag_telemetria.py`) e GitHub Actions (`.github/workflows/ci.yml`) |
| LGPD | pseudonimização HMAC, cofre fora do lake, k-anonimato nas zonas, TTL no ClickHouse |

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

python -m telemetria.pipeline      # simula, extrai, processa, valida e gera o relatório (~2 min)
python -m pytest -q                # 36 testes
python -m telemetria.pipeline --sem-simular --incremental   # reprocessa só o que chegou de novo
python -m telemetria.consultas     # consultas SQL (DuckDB) direto nos Parquet
python -m telemetria.clickhouse_carga   # esquema + consultas no ClickHouse embarcado (chdb; no Windows, ver abaixo)
python -m telemetria.osm           # map matching nas ruas reais do Ipiranga
pip install jupyterlab && jupyter lab notebooks/   # análise exploratória dos resultados
uvicorn telemetria.api:app         # API em http://127.0.0.1:8000/docs
```

Com Docker: `docker compose up --build` sobe a API, a API do fornecedor e o ClickHouse
(`python -m telemetria.clickhouse_carga --host localhost` carrega o banco). O OSRM precisa preparar o
grafo do Sudeste uma vez: `docker compose --profile preparo run --rm osrm-preparo` (baixa ~1 GB do Geofabrik).
O Valhalla não sobe por padrão: `docker compose --profile valhalla up valhalla` (ou `make valhalla`); na primeira
vez ele baixa o mesmo recorte do Sudeste e constrói os tiles em `data/valhalla/`, o que demora.

No Windows (o `chdb` não tem wheel para Windows), o serviço `dev` é um ambiente Linux com tudo instalado
e o projeto montado em `/app`:

```bash
docker compose --profile dev run --rm dev python -m telemetria.pipeline   # gera relatorio/ e o mapa HTML
docker compose --profile dev run --rm dev python -m pytest -q
docker compose --profile dev run --rm dev python -m telemetria.clickhouse_carga   # ClickHouse embarcado (chdb)
```

Saídas: `relatorio/mapa_zonas_risco.html` (mapa interativo com camadas, ~3 MB, gerado ao rodar o pipeline e por isso fora do Git), `relatorio/figuras/`,
`relatorio/resultado.json` (todas as métricas), `data/gold/` (tabelas) e `data/gold/geo/telemetria.gpkg`
(abre no QGIS).

## O que cada etapa faz e por quê

**1. Extração (`extracao.py`).** A API do fornecedor (`fonte_api.py`, simulada) exige token, pagina os
dados e falha de vez em quando (HTTP 429 com `Retry-After` e 503). A extração repete com espera
exponencial e *jitter*, grava cada dia de forma atômica (arquivo temporário + rename) e guarda uma marca
d'água: dias completos não são baixados de novo; o último dia sempre é, porque dado atrasado chega.
Na execução de referência, 7 falhas foram absorvidas pelo retry sem perder nenhuma linha.

**2. Ingestão (`ingestao.py`).** Valida um contrato de dados (colunas, tipos, faixas) e manda o que quebra
o contrato para quarentena, em vez de derrubar o pipeline. Placa e matrícula viram pseudônimos
(HMAC-SHA256 com chave secreta) já na bronze. Grava Parquet particionado por data local, com arquivo de
origem e hora de ingestão (linhagem). No modo `--incremental`, um hash SHA-256 por arquivo diz o que é
novo ou mudou, e só as partições afetadas são regravadas. Rodar duas vezes não muda nada (idempotente).

**3. Limpeza (`limpeza.py`, `kalman.py`).** Regras em ordem, cada ponto recebe o primeiro motivo de
descarte: duplicado; fora da área ou (0,0); HDOP > 5; e salto, quando a velocidade implícita até o
ponto anterior **e** até o próximo passa de 180 km/h. Depois, **filtro de Kalman** de velocidade
constante: o HDOP de cada ponto vira a incerteza da medida (ponto ruim pesa menos) e a inércia do
veículo segura o tremido. Como o pipeline roda em lote, o **suavizador RTS** passa de trás para frente
e usa também os pontos seguintes. Resultado no gabarito: erro de 5,2 m (bruto), 3,9 m (mediana móvel),
4,4 m (Kalman só para frente, que é o que daria para fazer em tempo real) e 2,7 m (Kalman + RTS).

**4. Viagens e paradas (`viagens.py`).** Detecção de *stay points* (Li et al., 2008): parada é ficar
num raio de 120 m por pelo menos 5 min. Semáforo e trânsito não viram parada. Lacuna de sinal maior
que 30 min encerra a viagem. A ignição não entra na regra (nem todo rastreador envia) e serve de conferência.

**5. Map matching (`malha.py`, `osm.py`, `osrm.py`, `valhalla.py`).** Para saber o limite de velocidade é preciso saber
em que via o carro está. O método é um **HMM com Viterbi** (Newson & Krumm, 2009): os estados ocultos
são as vias candidatas; a emissão diz que o GPS cai perto da via certa; a transição diz que a distância
pela rua entre dois pontos deve ser parecida com a distância em linha reta. O Viterbi escolhe a sequência
mais provável da viagem inteira, em vez de decidir ponto a ponto.
- Na grade simulada, o ganho é pequeno (99,5% → 99,9% sem o rumo; com o rumo, os dois métodos chegam a 100%).
- Nas **ruas reais do Ipiranga** (14 mil trechos do OpenStreetMap, grafo com 11 mil cruzamentos), viagens
  simuladas pela rota mais rápida mostram a diferença: com GPS bom (5 m), o limite certo sobe de 93% para
  98% e a via certa de 89% para 94%; com GPS ruim de cânion urbano (15 m), o limite certo sobe de 80% para 88%.
  O erro que sobra está em avenidas de pista dupla, porque o grafo aqui ignora a mão de direção.
  Em produção, o OSRM (`osrm.py` + `docker-compose.yml`) faz o mesmo HMM com o grafo completo.
- **OSRM x Valhalla.** Os dois fazem o HMM em C++ sobre o grafo completo do OSM (com mão de direção). O OSRM
  é mais rápido e devolve a posição casada e o nome da via. O Valhalla (`/trace_attributes`) devolve, para
  cada trecho casado, o limite de velocidade e a classe da via, que é exatamente o que o score de excesso
  de velocidade precisa. Quando o OSM não tem o limite, `valhalla.py` usa o padrão da classe de via
  (`LIMITE_PADRAO` de `osm.py`) e marca a origem do valor (`limite_origem`).
- As ruas vêm do tema *transportation* da Overture Maps, que é derivado do OSM e fica em GeoParquet no S3:
  o código lê só os *row groups* cuja bbox cruza o bairro (2 MB em vez do planeta). Também dá para baixar
  direto do OSM com osmnx (`osm.baixar_osmnx`). Limite de velocidade: tag `maxspeed` do OSM (20% das vias)
  ou padrão do CTB pela classe da via.

**6. Eventos (`eventos.py`).** Aceleração derivada da velocidade do GPS. Frenagem brusca abaixo de
−3,5 m/s², arrancada acima de +3,2 m/s², ambas acima de 20 km/h. Excesso de velocidade: mais de 10%
acima do limite da via (vindo do map matching) por pelo menos 6 s.

Frenagem dividida entre duas amostras: das frenagens perdidas pela regra de −3,5 m/s², 89 de 93
começavam exatamente no instante de uma amostra. Uma freada de ~2 s cai então metade em cada intervalo
de 2 s, e nenhum dos dois passa do limiar (cada um fica entre −2 e −3,5 m/s²). Regra extra: também é
freada quando a média de dois intervalos seguidos é ≤ −2,4 m/s² e cada um é ≤ −1,8 m/s². No gabarito,
o recall sobe de 64% para 77% sem nenhum falso positivo. Baixar só o limiar não funciona: com −2,6 m/s²
o recall vai a 82%, mas surgem 50 falsos positivos (frenagens normais em semáforo).

**7. Zonas de risco H3 (`zonas.py`) e a comparação com S2 e Geohash (`grades.py`).** Hexágonos de
resolução 9 (~0,1 km²). Taxa = eventos por 100 km rodados dentro do hexágono, ajustada por **bayesiano
empírico** (Poisson-Gama): hexágono com pouca exposição é puxado para a média, a mesma ideia da
credibilidade atuarial. Só são publicados hexágonos com ≥ 5 km e ≥ 3 veículos distintos.
Por que H3? Comparando nas mesmas frenagens (`relatorio/grades_h3_s2_geohash.csv`):

| Grade | Área média | Vizinhos | Cruzamentos perigosos no top 10 |
|---|---|---|---|
| H3 res 9 | 0,106 km² | 6, todos à mesma distância | 4 de 4 |
| S2 nível 15 | 0,065 km² | 8 (lado ≠ diagonal) | 4 de 4 |
| Geohash 6 | 0,684 km² | 8 (lado ≠ diagonal) | 2 de 4 (célula grande demais) |
| Geohash 7 | 0,021 km² | 8 (lado ≠ diagonal) | 4 de 4 |

Todas acham os pontos críticos na escala certa. O H3 ganha na suavização entre vizinhos (anel de
6 equidistantes) e na área estável; o S2 é melhor para cobrir polígonos e indexar em banco; o Geohash
tem saltos de escala grandes (×32 por nível) e vizinhos com prefixos diferentes nas bordas.

**8. Pontos críticos por densidade: DBSCAN x HDBSCAN (`agrupamentos.py`).** Os dois rodam com métrica
haversine sobre os mesmos eventos bruscos. O H3 diz *qual a taxa de cada pedaço fixo do mapa*; os
algoritmos de densidade dizem *onde os eventos se amontoam*, com o formato real.
- **DBSCAN** precisa de um raio: eps = 120 m, escolhido no joelho do gráfico de k-distância.
- **HDBSCAN** não precisa de eps (só do tamanho mínimo do cluster) e lida com regiões de densidades
  diferentes, construindo a hierarquia de clusters e ficando com os mais estáveis.

| | DBSCAN | HDBSCAN |
|---|---|---|
| Pontos críticos | 7 | 29 |
| Eventos dentro de algum cluster | 18% | 64% |
| Clusters a até 300 m de um hexágono H3 de risco alto | 71% | 38% |
| Posição dos 4 cruzamentos do gabarito | 1, 2, 4 e 3 | 1, 14, 9 e 2 |

O DBSCAN isolou os pontos críticos compactos e pôs os 4 cruzamentos no topo. O HDBSCAN cobriu muito mais
eventos, mas "escorreu" ao longo das avenidas e fragmentou o risco em mais clusters. Aqui o DBSCAN com eps
calibrado prioriza melhor; o HDBSCAN compensa quando a densidade muda muito entre regiões (centro x
periferia) e não existe um eps único. A figura 6 mostra os dois lado a lado. DBSCAN também agrupa as
**paradas** em locais habituais (depósitos, clientes).

**9. Viagens anômalas (`anomalias.py`).** Isolation Forest (não supervisionado) com atributos da
viagem e com o quanto o horário foge do padrão **daquele** motorista. Limite honesto: uso indevido às
2h de um motorista do turno da noite não parece estranho para o modelo; aí entra a cerca eletrônica.

**10. Cercas eletrônicas (`cercas.py`).** A base de cada veículo é aprendida dos dados: o local (cluster
DBSCAN de paradas) onde ele passa mais horas parado. A cerca é o polígono convexo dessas paradas com
buffer de 150 m, em metros (SIRGAS 2000 / UTM 23S). Um *spatial join* do GeoPandas diz se cada ponto está
dentro; sair da base entre 0h e 5h gera alerta de prioridade alta. Pegou os 6 roubos (inclusive os com
bloqueador, porque a saída acontece antes de o sinal cair) e as 4 saídas de uso indevido, sem nenhum falso.

**11. Score de risco (`score.py`).** 75% comportamento (frenagens e arrancadas por 100 km, % do tempo
acima do limite) e 25% exposição (% de km à noite, % de km em zonas de risco). Cada indicador vira
percentil dentro da frota; as taxas passam por encolhimento bayesiano antes. Saída de 0 a 100.

**11b. Validação com sinistros (`sinistros.py`).** O score só vale se quem tem score alto sinistra mais.
Sinistro é raro (da ordem de 1 a cada 10 veículos por ano) e a frota simulada tem 15 veículos em 10 dias:
não há sinistro para modelar. Então o pipeline monta uma **carteira sintética de 20 mil veículos-ano**:
- **indicadores**: cópula gaussiana sobre as distribuições medidas na frota. Cada indicador é "zero ou
  não" (27% das apólices têm zero de tempo em excesso e 40% zero de km noturno, como na frota) mais uma
  distribuição só dos positivos: lognormal para as taxas por 100 km e logit-normal para os percentuais,
  que ficam sempre entre 0 e 100. As correlações vêm dos postos dos 15 motoristas, encolhidas pela metade;
- **sinistros**: gerados a partir dos indicadores *reais* por um processo conhecido; os modelos só veem
  os indicadores *medidos*, com ruído. Esse ruído atenua os coeficientes em cerca de 4% (1/√1,09).

Em cima dela, três GLMs com ligação log (scikit-learn), com log(1 + indicador) padronizado e log(km/ano):
- **frequência**: nº de sinistros ~ Poisson. `exp(coeficiente)` é a razão de taxas: freadas +1 desvio-padrão
  → 1,41x mais sinistros (verdade 1,35x). A elasticidade da km saiu 0,67 (verdade 0,70): dobrar a km não
  dobra o risco;
- **severidade**: custo médio por sinistro ~ Gama, só nas apólices com sinistro, com peso = nº de sinistros;
- **prêmio puro**: custo total ~ Tweedie (p = 1,5), que junta a massa de zeros e a cauda do custo num modelo
  só. Aqui frequência e severidade dependem de indicadores diferentes, então o produto frequência ×
  severidade (também calculado) é mais fiel que um Tweedie com dispersão constante.

A comparação com o score usa só a parte de **comportamento** (o GLM sem o termo da km, porque o score não
usa a km), por km rodado e no conjunto de teste (30%). A métrica é o Gini da curva de Lorenz dividido pelo
Gini da própria verdade (o "Gini possível"); o lift da figura 12 usa decis com a mesma km cada. Uma carteira só é um sorteio, então o resultado é
a média de 10 sementes. No cenário principal os efeitos verdadeiros foram escolhidos parecidos com os pesos
do score, **por isso o score vai bem**: score e GLM empatam (96% ± 3 do Gini possível cada). No cenário em
que a verdade discorda dos pesos (noite e zonas de risco pesam mais que freadas), o score cai para
70% ± 11 e o GLM fica em 93% ± 4, porque aprende os pesos com os sinistros.

Conclusão honesta: isso valida o **método**, não os pesos, e nenhum sinistro real foi usado. Com sinistros
reais, a carteira sintética dá lugar à tabela de apólices x sinistros, com a exposição de cada apólice em
anos (o código hoje supõe 1 ano por linha). Saídas: a figura 12 e
`data/gold/sinistro_esperado_motoristas.parquet` (frequência, custo médio e prêmio puro esperados por
motorista da frota).

**12. Alertas de segurança (`seguranca.py`).** Movimento com ignição desligada (guincho/prancha);
silêncio em movimento por 200 s (possível bloqueador de sinal); reaparecimento a mais de 1 km de onde
sumiu. Alertas do mesmo veículo a menos de 30 min viram uma ocorrência só.

**13. Entrega.** API FastAPI lendo a gold com DuckDB (`/motoristas`, `/zonas-risco` em GeoJSON,
`/risco-local?lat=&lon=`, `/viagens/anomalas`, `/seguranca/ocorrencias`), consultas SQL, mapa folium com
camadas (zonas, velocidade por via, cercas, trajetórias de roubo, DBSCAN...), GeoPackage e ClickHouse.

**14. ClickHouse (`clickhouse/`).** Para o volume real (centenas de milhares de rastreadores, centenas de
milhões de pontos por dia): tabela `MergeTree` particionada por mês e ordenada por `(veiculo_id, ts)`,
que é a leitura da central ("a trilha deste veículo agora"); codecs `DoubleDelta`/`Gorilla` para tempo e
coordenadas; a célula H3 calculada na inserção (`geoToH3`); e uma *materialized view* que mantém o agregado
diário por hexágono, para o mapa de risco não varrer os pontos brutos. TTL de 5 anos para a retenção.
O esquema e as consultas (lacunas de sinal com função de janela, km por dia com `geoDistance`) rodam no
CI com o chdb, o ClickHouse embarcado.

**15. Orquestração.** DAG do Airflow (`orquestracao/dag_telemetria.py`): extrair → ingerir incremental →
silver/gold → ClickHouse + testes de qualidade, todo dia às 3h, com retries exponenciais e *backfill*
seguro porque cada etapa é idempotente. O GitHub Actions roda os testes e o pipeline a cada push.

## Limitações (e o que eu faria com dados reais)

- **Dados simulados.** A frota roda numa grade com vias de 40, 60 e 90 km/h, porque é ela que dá o
  gabarito para medir cada etapa. As ruas reais do OSM entram no map matching (etapa 5), com viagens
  simuladas sobre elas. O grafo do OSM aqui é não direcionado (sem mão de direção).
- **Frenagem só por GPS a cada 2 s ainda perde ~1/4 dos eventos curtos.** Rastreadores com
  acelerômetro (10–100 Hz) resolvem; o pipeline aceita o evento vindo do dispositivo. Os limiares da
  regra de frenagem dividida foram calibrados no simulador e precisam ser validados com eventos
  confirmados por acelerômetro.
- **Os sinistros são simulados.** A etapa 11b mostra que o método funciona e que o GLM recupera os
  efeitos, mas os pesos do score só podem ser calibrados com sinistros reais (frequência e severidade)
  e com variáveis que a telemetria não vê (idade do veículo, tipo de uso, região de pernoite). As
  distribuições da carteira vêm de só 15 motoristas, e o cenário principal foi desenhado parecido com os
  pesos do score.
- **Alertas de roubo** em dados reais terão mais falso positivo (garagem subterrânea, área de sombra);
  os limiares devem ser ajustados com o histórico de ocorrências confirmadas.
- **Escala.** Pandas aqui; com 230 mil veículos transmitindo, o mesmo desenho vai para processamento por
  partição (data/veículo) em Spark ou Polars, ClickHouse como armazenamento analítico e alertas em streaming.
- **O DAG do Airflow, o OSRM e o Valhalla não rodam no CI** (precisam de servidor e do grafo do OSM); os
  clientes OSRM e Valhalla são testados com respostas gravadas.

## Privacidade (LGPD)

- Pseudonimização na entrada; a tabela de-para fica fora do data lake (`data/cofre/`, fora do Git).
- Minimização: a gold não guarda placa nem nome; mapas públicos só com dados agregados em H3.
- k-anonimato nas zonas: hexágono só é publicado com pelo menos 3 veículos distintos.
- Localização de paradas recorrentes (e as cercas de base) pode revelar endereço: fica na camada restrita.
- Retenção definida no banco (TTL no ClickHouse); prazos finais a combinar com o jurídico.

## Estrutura

```
telemetria/      simulador, fonte_api, extracao, ingestao, limpeza, kalman, viagens, malha, eventos,
                 zonas, grades, agrupamentos, anomalias, cercas, score, sinistros, seguranca, osm, osrm,
                 valhalla, clickhouse_carga, avaliacao, mapas, api, pipeline, config
clickhouse/      esquema (MergeTree, materialized view) e consultas
sql/             consultas DuckDB
notebooks/       análise exploratória dos resultados (Jupyter, já executado)
orquestracao/    DAG do Airflow
tests/           36 testes (unidade, ponta a ponta, API, extração, incremental, ClickHouse, OSRM, Valhalla, GLM)
data/osm/        vias do Ipiranga (OpenStreetMap via Overture, ODbL)
data/gold/       tabelas finais (Parquet) e camadas geográficas (GeoPackage, GeoJSON)
relatorio/       mapa, figuras e métricas geradas
```

Todos os limiares de negócio ficam em `telemetria/config.py`, num lugar só, para serem discutidos e versionados.

Dados de vias © colaboradores do OpenStreetMap, licença ODbL, distribuídos pela Overture Maps Foundation.
