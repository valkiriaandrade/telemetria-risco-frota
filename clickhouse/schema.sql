-- Esquema ClickHouse para a telemetria (testado com chdb, o ClickHouse embarcado em Python).
-- Ideia: posições brutas chegam numa tabela MergeTree ordenada por (veiculo_id, ts), que é o
-- padrão de leitura ("a trilha deste veículo neste período"). Agregados por hexágono H3 são
-- mantidos em tempo de inserção por uma materialized view, então o mapa de risco não precisa
-- varrer bilhões de pontos.

CREATE DATABASE IF NOT EXISTS telemetria;

-- 1) Pontos de GPS (camada silver). ~200 mil rastreadores x 1 ponto/30 s = ~576 milhões/dia.
CREATE TABLE IF NOT EXISTS telemetria.pontos
(
    veiculo_id      LowCardinality(String),      -- pseudonimizado (HMAC), nunca a placa
    motorista_id    LowCardinality(String),
    ts              DateTime64(3, 'UTC') CODEC(DoubleDelta, ZSTD(3)),
    lat             Float64 CODEC(Gorilla, ZSTD(3)),
    lon             Float64 CODEC(Gorilla, ZSTD(3)),
    velocidade_kmh  Float32 CODEC(Gorilla, ZSTD(3)),
    direcao         Float32,
    hdop            Float32,
    ignicao         UInt8,
    viagem_id       Nullable(String),
    h3_9            UInt64 MATERIALIZED geoToH3(lon, lat, 9)   -- calculado na inserção; (lon, lat) até o ClickHouse 25.4, clickhouse_carga.py ajusta
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (veiculo_id, ts)
TTL toDateTime(ts) + INTERVAL 5 YEAR DELETE;      -- retenção (LGPD: guardar só o necessário)

-- 2) Agregado diário por hexágono H3, mantido pela materialized view abaixo.
CREATE TABLE IF NOT EXISTS telemetria.h3_diario
(
    dia          Date,
    h3_9         UInt64,
    pontos       SimpleAggregateFunction(sum, UInt64),
    veiculos     AggregateFunction(uniq, String),
    vel_media    AggregateFunction(avg, Float32)
)
ENGINE = AggregatingMergeTree
PARTITION BY toYYYYMM(dia)
ORDER BY (h3_9, dia);

CREATE MATERIALIZED VIEW IF NOT EXISTS telemetria.mv_h3_diario TO telemetria.h3_diario AS
SELECT
    toDate(ts, 'America/Sao_Paulo')     AS dia,
    geoToH3(lon, lat, 9)                AS h3_9,
    count()                             AS pontos,
    uniqState(veiculo_id)               AS veiculos,
    avgState(velocidade_kmh)            AS vel_media
FROM telemetria.pontos
GROUP BY dia, h3_9;

-- 3) Eventos de condução (camada gold).
CREATE TABLE IF NOT EXISTS telemetria.eventos
(
    tipo            LowCardinality(String),
    viagem_id       String,
    veiculo_id      LowCardinality(String),
    motorista_id    LowCardinality(String),
    ts              DateTime64(3, 'UTC'),
    lat             Float64,
    lon             Float64,
    velocidade_kmh  Float32,
    limite_kmh      Float32,
    acel_ms2        Nullable(Float32)
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (tipo, motorista_id, ts);
