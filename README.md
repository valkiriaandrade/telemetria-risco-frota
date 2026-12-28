# Telemetria veicular: do GPS bruto ao risco

Pipeline de ponta a ponta em Python para dados de rastreadores veiculares: extrai os dados da API do
rastreador, limpa o ruído do GPS (regras + filtro de Kalman), reconstrói viagens e paradas, casa o
trajeto com as ruas reais do OpenStreetMap (map matching por HMM), mede o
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

Frota simulada de 15 veículos rodando nas **ruas reais do Ipiranga, em São Paulo** (grafo do OpenStreetMap,
rota mais rápida), 10 dias, ~279 mil pontos de GPS (a cada 2 s em movimento). Como a simulação tem
gabarito, cada etapa foi medida:

| Etapa | Resultado medido |
|---|---|
| Filtro de saltos de GPS (multipercurso) | precisão 100%, recall 97,0% |
| Suavização do GPS (erro em relação à posição real) | bruto 4,8 m → mediana móvel 4,4 m → **Kalman + RTS 2,8 m** (p95: 9,4 → 4,8 m) |
| Viagens reconstruídas (stay points) | 1.192 detectadas para 1.215 reais; 1.184 casam (sobreposição de pelo menos 50% do tempo da viagem real): precisão 99,3%, recall 97,4% |
| Frenagens bruscas (só GPS, 2 s) | precisão 99,7%, recall 80% (seria 68% sem a regra da frenagem dividida entre duas amostras, ver etapa 6) |
| Arrancadas bruscas | precisão 100%, recall 73% |
| Map matching nas **ruas reais do Ipiranga (OSM)** | limite de velocidade certo na frota (GPS já suavizado): 97,7% → **99,9%**; com GPS bruto: 93% → **98%** (5 m) e 80% → **88%** (15 m), via mais próxima → HMM (na frota, HMM com o rumo do GPS; só o rumo, sem HMM, já dá 99,9%) |
| Cruzamentos perigosos (4 no gabarito) | os 4 entre as 5 primeiras posições do ranking H3 (entre 158 hexágonos publicáveis); os 4 também achados pelo DBSCAN e pelo HDBSCAN |
| Pontos críticos: DBSCAN x HDBSCAN | DBSCAN: 12 pontos, os 4 cruzamentos nas posições 1 a 4; HDBSCAN: 27 clusters menores, os 4 cruzamentos nas posições 1, 2, 3 e 6 |
| Score de risco x agressividade real | correlação de Spearman 0,85 (IC 95% de 0,54 a 0,96, são só 15 motoristas); só a parte de comportamento: 0,93 (0,76 a 0,98). No simulador é a agressividade que gera os eventos: isto testa a medição, não o poder de prever sinistro |
| Roubos simulados (3 por guincho, 3 com bloqueador) | 6 de 6 detectados pelas regras de sinal; guincho em ~1 min (o alerta exige 300 m de deslocamento); bloqueador em 4 min |
| Cerca eletrônica da base (saída entre 0h e 5h) | 6 de 6 roubos e 4 de 4 usos indevidos, **nenhum alarme falso** |
| Uso indevido de madrugada (8 viagens) | as 8 marcadas pelo Isolation Forest (24 marcadas no total); as 8 entre as 20 mais suspeitas de 1.192 |
| Sinistros: GLM Poisson numa carteira sintética de 20 mil veículos-ano (nenhum sinistro real) | efeitos recuperados (tempo em excesso: razão de taxas 1,28 por desvio-padrão, verdade 1,22; freadas 1,34, verdade 1,35; elasticidade da km 0,74, verdade 0,70); no cenário desenhado parecido com os pesos do score, score e GLM empatam perto do Gini possível (97% ± 3 cada, em 10 sementes); quando a verdade discorda dos pesos, o score cai para 57% ± 9 e o GLM fica em 92% ± 6 |

Para explorar esses resultados com gráficos e tabelas, veja o notebook de análise exploratória
[`notebooks/01_eda_resultados.ipynb`](notebooks/01_eda_resultados.ipynb), que o GitHub mostra já executado.

## Tecnologias x onde estão no código

| Tema | Onde |
|---|---|
| Python, POO, testes | `telemetria/` (classes `MalhaOSM`, `ModeloSinistros`, dataclasses `Limiares`, `Motorista`), `tests/` com **52 testes** (pytest) |
| APIs | extração com retry/backoff em `extracao.py` contra a API do fornecedor (`fonte_api.py`); API de consumo em `api.py` (FastAPI) |
| ETL e camadas | raw → bronze → silver → gold (`ingestao.py`, `limpeza.py`, `viagens.py`, `eventos.py`, ...), carga **incremental** e idempotente |
| Parquet | bronze particionada por data; silver e gold em Parquet; leitura com DuckDB e ClickHouse |
| Filtros de ruído de GPS | regras (`limpeza.py`) + **filtro de Kalman com suavizador RTS** (`kalman.py`) |
| Viagens, paradas, distâncias, velocidades | stay points (`viagens.py`), haversine e velocidade implícita (`geo.py`) |
| Map matching / OSM / OSRM / Valhalla | simulação e HMM + Viterbi no **grafo real do OpenStreetMap** (`malha_osm.py`, vetorizado; `osm.py` baixa as vias e faz o benchmark com GPS bruto; GeoPandas + Shapely + networkx); cliente OSRM `/match` (`osrm.py`), cliente Valhalla `/trace_attributes` com limite de velocidade por trecho (`valhalla.py`), os dois no `docker-compose.yml` |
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
python -m pytest -q                # 52 testes
python -m telemetria.pipeline --sem-simular --incremental   # reprocessa só o que chegou de novo
python -m telemetria.consultas     # consultas SQL (DuckDB) direto nos Parquet
python -m telemetria.clickhouse_carga   # esquema + consultas no ClickHouse embarcado (chdb; no Windows, ver abaixo)
python -m telemetria.osm           # map matching nas ruas reais do Ipiranga
pip install jupyterlab && jupyter lab notebooks/   # análise exploratória dos resultados
uvicorn telemetria.api:app         # API em http://127.0.0.1:8000/docs
```

Com Docker: `docker compose up --build` sobe a API, a API do fornecedor e o ClickHouse
(`python -m telemetria.clickhouse_carga --host localhost` carrega o banco). O OSRM precisa preparar o
grafo do Sudeste uma vez: `docker compose --profile preparo run --rm osrm-preparo` (baixa ~1 GB do Geofabrik)
e depois sobe com `docker compose --profile osrm up osrm`.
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
e usa também os pontos seguintes. Resultado no gabarito: erro de 4,8 m (bruto), 4,4 m (mediana móvel),
4,2 m (Kalman só para frente, que é o que daria para fazer em tempo real) e 2,8 m (Kalman + RTS).

**4. Viagens e paradas (`viagens.py`).** Detecção de *stay points* (Li et al., 2008): parada é ficar
num raio de 120 m por pelo menos 5 min. Semáforo e trânsito não viram parada. Lacuna de sinal maior
que 30 min encerra a viagem. O raio de 120 m engole a chegada e a saída, então a parada fica só com o
trecho parado: a frenagem de chegada e a arrancada de saída voltam para a viagem (no gabarito, o recall
das arrancadas sobe de 66% para 73% e o das frenagens de 77% para 80%). A ignição não entra na regra (nem todo rastreador envia) e serve de conferência.

**5. Map matching (`malha_osm.py`, `osm.py`, `osrm.py`, `valhalla.py`).** Para saber o limite de velocidade é preciso saber
em que via o carro está. O método é um **HMM com Viterbi** (Newson & Krumm, 2009): os estados ocultos
são as vias candidatas; a emissão diz que o GPS cai perto da via certa; a transição diz que a distância
pela rua entre dois pontos deve ser parecida com a distância em linha reta. O Viterbi escolhe a sequência
mais provável da viagem inteira, em vez de decidir ponto a ponto.
- O grafo é o das **ruas reais do Ipiranga** (14 mil trechos do OpenStreetMap, 11 mil cruzamentos). A frota
  inteira roda nele, e o pipeline casa cada viagem com ele (`malha_osm.py`): candidatos com STRtree, distância
  pela rua tirada de uma tabela nó a nó (Dijkstra com corte de 300 m) e só o laço do Viterbi em Python,
  ~240 mil pontos de viagem em cerca de 10 s. Com o GPS já suavizado pelo Kalman, o limite certo vai de 97,7%
  (via mais próxima) para 99,6% (HMM), 99,88% (via mais próxima com o rumo do GPS) e 99,91% (HMM com o rumo).
  Ou seja, com o GPS suavizado o rumo já resolve quase tudo; o HMM faz diferença com GPS bruto.
- Com GPS bruto (`osm.py`, viagens simuladas pela rota mais rápida, sem o Kalman) a diferença aparece mais:
  com GPS bom (5 m), o limite certo sobe de 93% para 98% e a via certa de 89% para 94%; com GPS ruim de
  cânion urbano (15 m), o limite certo sobe de 80% para 88%.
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

Frenagem dividida entre duas amostras: quase todas as frenagens perdidas pela regra de −3,5 m/s²
começavam exatamente no instante de uma amostra. Uma freada de ~2 s cai então metade em cada intervalo
de 2 s, e nenhum dos dois passa do limiar (cada um fica entre −2 e −3,5 m/s²). Regra extra: também é
freada quando a média de dois intervalos seguidos é ≤ −2,4 m/s² e cada um é ≤ −1,8 m/s². No gabarito,
o recall sobe de 68% para 80% sem nenhum falso positivo novo. Baixar só o limiar não funciona: com −2,6 m/s²
o recall vai a 85%, mas surgem 50 falsos positivos (frenagens normais em semáforo).

**7. Zonas de risco H3 (`zonas.py`) e a comparação com S2 e Geohash (`grades.py`).** Hexágonos de
resolução 9 (~0,1 km²). Taxa = eventos por 100 km rodados dentro do hexágono, ajustada por **bayesiano
empírico** (Poisson-Gama): hexágono com pouca exposição é puxado para a média, a mesma ideia da
credibilidade atuarial. O peso da média (k = 20 km) é fixado à mão, e "risco alto" é relativo: os 5% de maior taxa
da própria área. Só são publicados hexágonos com ≥ 5 km e ≥ 3 veículos distintos.
Por que H3? Comparando nas mesmas frenagens (`relatorio/grades_h3_s2_geohash.csv`):

| Grade | Área média | Vizinhos | Cruzamentos a até 300 m do centro de uma célula do top 10 |
|---|---|---|---|
| H3 res 9 | 0,106 km² | 6, todos à mesma distância | 4 de 4 |
| S2 nível 15 | 0,065 km² | 8 (lado ≠ diagonal) | 4 de 4 |
| Geohash 6 | 0,684 km² | 8 (lado ≠ diagonal) | 2 de 4 (célula grande: o centro fica longe; contando o cruzamento dentro da célula são 4 de 4) |
| Geohash 7 | 0,021 km² | 8 (lado ≠ diagonal) | 4 de 4 |

Todas acham os pontos críticos na escala certa. O H3 ganha na suavização entre vizinhos (anel de
6 equidistantes) e na área estável; o S2 é melhor para cobrir polígonos e indexar em banco; o Geohash
tem saltos de escala grandes (×32 por nível) e vizinhos com prefixos diferentes nas bordas.

**8. Pontos críticos por densidade: DBSCAN x HDBSCAN (`agrupamentos.py`).** Os dois rodam com métrica
haversine sobre os mesmos eventos bruscos. O H3 diz *qual a taxa de cada pedaço fixo do mapa*; os
algoritmos de densidade dizem *onde os eventos se amontoam*, com o formato real.
- **DBSCAN** precisa de um raio: eps = 120 m, escolhido com apoio do gráfico de k-distância (de 60 a 160 m os 4
  cruzamentos seguem no topo; com 200 m, dois se perdem).
- **HDBSCAN** não precisa de eps (só do tamanho mínimo do cluster) e lida com regiões de densidades
  diferentes, construindo a hierarquia de clusters e ficando com os mais estáveis.

| | DBSCAN | HDBSCAN |
|---|---|---|
| Pontos críticos | 12 | 27 |
| Eventos dentro de algum cluster | 69% | 69% |
| Raio (p90) do cluster mediano | ~190 m | ~110 m |
| Clusters a até 300 m de um hexágono H3 de risco alto | 33% | 52% |
| Posição dos 4 cruzamentos do gabarito | 3, 2, 1 e 4 | 6, 2, 3 e 1 |

Nas ruas reais os eventos se concentram nas avenidas e os dois agrupam a mesma fração deles. O DBSCAN junta
trechos vizinhos em poucos pontos maiores e pôs os 4 cruzamentos no topo. O HDBSCAN separa mais clusters,
mais compactos, mas deixou um cruzamento em 6º; a diferença de coincidência com o H3 não é conclusiva (4 de 12
x 14 de 27). O HDBSCAN também é sensível a empates de distância: com os mesmos eventos, outra ordem das linhas
ou outro ambiente pode levar a 22 clusters em vez de 27 (o código fixa a ordem das linhas; os 4 cruzamentos ficam
entre os 6 primeiros nos dois casos). O DBSCAN deu 12 em todas as ordens testadas. Para
uma lista curta de pontos a fiscalizar, o DBSCAN com eps calibrado prioriza melhor; o HDBSCAN compensa
num mapa detalhado e quando a densidade muda muito entre regiões (centro x periferia) e não existe um eps único. A figura 6 mostra os dois lado a lado. DBSCAN também agrupa as
**paradas** em locais habituais (depósitos, clientes).

**9. Viagens anômalas (`anomalias.py`).** Isolation Forest (não supervisionado) com atributos da
viagem e com o quanto o horário foge do padrão **daquele** motorista. Limite honesto: uso indevido às
2h de um motorista do turno da noite não parece estranho para o modelo; aí entra a cerca eletrônica.

**10. Cercas eletrônicas (`cercas.py`).** A base de cada veículo é aprendida dos dados: o local (cluster
DBSCAN de paradas) onde ele passa mais horas parado. A cerca é o polígono convexo dessas paradas com
buffer de 150 m, em metros (SIRGAS 2000 / UTM 23S). Um *spatial join* do GeoPandas diz se cada ponto está
dentro; sair da base entre 0h e 5h, depois de ficar 10 min ou mais estacionado nela, gera alerta de
prioridade alta. Um ou dois pontos fora entre pontos dentro são salto de GPS e não contam, e passar de carro
pela cerca numa entrega noturna também não. Pegou os 6 roubos (inclusive os com bloqueador, porque a saída
acontece antes de o sinal cair) e as 4 saídas de uso indevido, sem nenhum falso.

**11. Score de risco (`score.py`).** 75% comportamento (frenagens e arrancadas por 100 km, % do tempo
acima do limite) e 25% exposição (% de km à noite, % de km em zonas de risco). Cada indicador vira
percentil dentro da frota; as taxas passam por encolhimento bayesiano antes. Saída de 0 a 100.

**11b. Validação com sinistros (`sinistros.py`).** O score só vale se quem tem score alto sinistra mais.
Sinistro é raro (da ordem de 1 a cada 10 veículos por ano) e a frota simulada tem 15 veículos em 10 dias:
não há sinistro para modelar. Então o pipeline monta uma **carteira sintética de 20 mil veículos-ano**:
- **indicadores**: cópula gaussiana sobre as distribuições medidas na frota. Cada indicador é "zero ou
  não" (7% das apólices têm zero de tempo em excesso e 26% zero de km noturno, como na frota) mais uma
  distribuição só dos positivos: lognormal para as taxas por 100 km e logit-normal para os percentuais,
  que ficam sempre entre 0 e 100. As correlações vêm dos postos dos 15 motoristas, encolhidas pela metade;
- **sinistros**: gerados a partir dos indicadores *reais* por um processo conhecido; os modelos só veem
  os indicadores *medidos*, com ruído. Esse ruído atenua os coeficientes em cerca de 4% (1/√1,09).

Em cima dela, três GLMs com ligação log (scikit-learn), com log(1 + indicador) padronizado e log(km/ano):
- **frequência**: nº de sinistros ~ Poisson. `exp(coeficiente)` é a razão de taxas: tempo em excesso +1
  desvio-padrão → 1,28x mais sinistros (verdade 1,22x); freadas → 1,34x (verdade 1,35x). São números de um
  sorteio só: com outra semente eles oscilam. A elasticidade da km saiu 0,74
  (verdade 0,70): dobrar a km não dobra o risco;
- **severidade**: custo médio por sinistro ~ Gama, só nas apólices com sinistro, com peso = nº de sinistros;
- **prêmio puro**: custo total ~ Tweedie (p = 1,5), que junta a massa de zeros e a cauda do custo num modelo
  só. Aqui frequência e severidade dependem de indicadores diferentes, então o produto frequência ×
  severidade (também calculado) é mais fiel que um Tweedie com dispersão constante.

A comparação com o score usa só a parte de **comportamento** (o GLM sem o termo da km, porque o score não
usa a km), por km rodado e no conjunto de teste (30%). A métrica é o Gini da curva de Lorenz dividido pelo
Gini da própria verdade (o "Gini possível"); o lift da figura 12 usa decis com a mesma km cada. Uma carteira só é um sorteio, então o resultado é
a média de 10 sementes. No cenário principal os efeitos verdadeiros foram escolhidos parecidos com os pesos
do score, **por isso o score vai bem**: score e GLM empatam (97% ± 3 do Gini possível cada). No cenário em
que a verdade discorda dos pesos (noite e zonas de risco pesam mais que freadas), o score cai para
57% ± 9 e o GLM fica em 92% ± 6, porque aprende os pesos com os sinistros.

Conclusão honesta: isso valida o **método**, não os pesos, e nenhum sinistro real foi usado. Com sinistros
reais, a carteira sintética dá lugar à tabela de apólices x sinistros, com a exposição de cada apólice em
anos (o código hoje supõe 1 ano por linha). Saídas: a figura 12 e
`data/gold/sinistro_esperado_motoristas.parquet` (frequência, custo médio e prêmio puro esperados por
motorista da frota).

**12. Alertas de segurança (`seguranca.py`).** Movimento com ignição desligada (guincho/prancha);
silêncio por 200 s de quem andava no último minuto, mesmo que o sinal ainda não tenha voltado (possível bloqueador de sinal; o bloqueador pode ser
ligado com o carro parado num semáforo); reaparecimento a mais de 1 km de onde sumiu. Alertas do mesmo
veículo a menos de 30 min viram uma ocorrência só.

**13. Entrega.** API FastAPI lendo a gold com DuckDB (`/motoristas`, `/zonas-risco` em GeoJSON,
`/risco-local?lat=&lon=`, `/viagens/anomalas`, `/seguranca/ocorrencias`), consultas SQL, mapa folium com
camadas (zonas, velocidade por via, cercas, trajetórias de roubo, DBSCAN...), GeoPackage e ClickHouse.

**14. ClickHouse (`clickhouse/`).** Para o volume real (centenas de milhares de rastreadores, centenas de
milhões de pontos por dia): tabela `MergeTree` particionada por mês e ordenada por `(veiculo_id, ts)`,
que é a leitura da central ("a trilha deste veículo agora"); codecs `DoubleDelta`/`Gorilla` para tempo e
coordenadas; a célula H3 calculada na inserção (`geoToH3`, cuja ordem
dos argumentos mudou na versão 25.5: a carga confere a do motor contra a biblioteca `h3`); e uma *materialized view* que mantém o agregado
diário por hexágono, para o mapa de risco não varrer os pontos brutos. TTL de 5 anos para a retenção.
O esquema e as consultas (lacunas de sinal com função de janela, km por dia com `geoDistance`) rodam no
CI com o chdb, o ClickHouse embarcado.

**15. Orquestração.** DAG do Airflow (`orquestracao/dag_telemetria.py`): extrair → ingerir incremental →
silver/gold → ClickHouse + testes de qualidade, todo dia às 3h, com retries exponenciais e *backfill*
seguro porque cada etapa é idempotente. O GitHub Actions roda os testes e o pipeline a cada push.

## Limitações (e o que eu faria com dados reais)

- **Dados simulados.** As ruas e os limites de velocidade são os reais do OSM, mas motoristas, entregas,
  eventos e ruído do GPS são simulados, para ter o gabarito que mede cada etapa. O grafo aqui é não
  direcionado (sem mão de direção), então uma rota simulada pode usar uma rua de mão única no sentido
  errado. A grade sintética (`malha.py`) ficou só como laboratório do teste unitário do HMM.
  O simulador separa bem o normal do brusco (desaceleração normal até 2,6 m/s², brusca a partir de 4,5) e o
  Kalman usa o mesmo modelo de ruído do simulador: as precisões perto de 100% e o ganho do Kalman são um teto otimista.
- **Frenagem só por GPS a cada 2 s ainda perde ~1/5 das freadas e ~1/4 das arrancadas.** Rastreadores com
  acelerômetro (10–100 Hz) resolvem; o pipeline aceita o evento vindo do dispositivo. Os limiares da
  regra de frenagem dividida foram calibrados no simulador e precisam ser validados com eventos
  confirmados por acelerômetro.
- **Os sinistros são simulados.** A etapa 11b mostra que o método funciona e que o GLM recupera os
  efeitos, mas os pesos do score só podem ser calibrados com sinistros reais (frequência e severidade)
  e com variáveis que a telemetria não vê (idade do veículo, tipo de uso, região de pernoite). As
  distribuições da carteira vêm de só 15 motoristas, e o cenário principal foi desenhado parecido com os
  pesos do score.
- **Alertas de roubo** já têm falso positivo na simulação: 9 das 15 ocorrências são buracos de sinal
  simulados (túneis) fora da madrugada, e 4 delas sobem para prioridade alta porque o veículo reaparece a mais
  de 1 km. Em dados reais haverá mais (garagem subterrânea, área de sombra); os limiares devem ser ajustados
  com o histórico de ocorrências confirmadas, e um mapa das áreas de sombra conhecidas tira boa parte deles.
- **Escala.** Pandas aqui; com 200 mil veículos transmitindo, o mesmo desenho vai para processamento por
  partição (data/veículo) em Spark ou Polars, ClickHouse como armazenamento analítico e alertas em streaming.
- **O DAG do Airflow, o OSRM e o Valhalla não rodam no CI** (precisam de servidor e do grafo do OSM); os
  clientes OSRM e Valhalla são testados com respostas gravadas.

## Privacidade (LGPD)

- Pseudonimização na entrada; a tabela de-para fica fora do data lake (`data/cofre/`, fora do Git).
- Minimização: a gold não guarda placa nem nome; com dados reais, um mapa público teria só as camadas agregadas em H3.
- k-anonimato nas zonas: hexágono só é publicado com pelo menos 3 veículos distintos.
- Localização de paradas recorrentes (e as cercas de base) pode revelar endereço: com dados reais fica na camada restrita.
- Aqui as paradas, cercas, viagens e trajetos estão no Git e no mapa só porque a frota é simulada; com dados reais, ficariam fora dos dois.
- A API não tem autenticação e, sem `TELEMETRIA_CHAVE_HMAC`, os pseudônimos usam uma chave de desenvolvimento pública: as duas coisas precisam mudar em produção.
- Retenção definida no banco (TTL no ClickHouse); prazos finais a combinar com o jurídico.

## Estrutura

```
telemetria/      simulador, fonte_api, extracao, ingestao, limpeza, kalman, viagens, malha_osm, malha, eventos,
                 zonas, grades, agrupamentos, anomalias, cercas, score, sinistros, seguranca, osm, osrm,
                 valhalla, clickhouse_carga, avaliacao, mapas, api, pipeline, config
clickhouse/      esquema (MergeTree, materialized view) e consultas
sql/             consultas DuckDB
notebooks/       análise exploratória dos resultados (Jupyter, já executado)
orquestracao/    DAG do Airflow
tests/           52 testes (unidade, ponta a ponta, API, extração, incremental, ClickHouse, OSRM, Valhalla, GLM)
data/osm/        vias do Ipiranga (OpenStreetMap via Overture, ODbL)
data/gold/       tabelas finais (Parquet) e camadas geográficas (GeoPackage, GeoJSON)
relatorio/       mapa, figuras e métricas geradas
```

Os principais limiares de negócio ficam em `telemetria/config.py`; os específicos (alertas, cercas, DBSCAN de eventos) ficam no topo de cada módulo.

Dados de vias © colaboradores do OpenStreetMap, licença ODbL, distribuídos pela Overture Maps Foundation.
