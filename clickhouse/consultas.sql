-- name: freadas_por_hexagono
-- Hexágonos H3 com mais frenagens bruscas por 1.000 pontos (direto no ClickHouse, com geoToH3).
SELECT h3ToString(geoToH3(lon, lat, 9)) AS h3, count() AS freadas,
       uniqExact(veiculo_id) AS veiculos
FROM telemetria.eventos
WHERE tipo = 'freada_brusca'
GROUP BY h3
HAVING veiculos >= 3
ORDER BY freadas DESC
LIMIT 10;

-- name: mapa_h3_da_view
-- Lê o agregado mantido pela materialized view (merge dos estados parciais).
SELECT h3ToString(h3_9) AS h3, sum(pontos) AS pontos, uniqMerge(veiculos) AS veiculos,
       round(avgMerge(vel_media), 1) AS vel_media_kmh
FROM telemetria.h3_diario
GROUP BY h3_9
ORDER BY pontos DESC
LIMIT 10;

-- name: trilha_do_veiculo
-- Leitura típica da central: a trilha de um veículo num intervalo (usa a ordenação da tabela).
SELECT ts, lat, lon, velocidade_kmh, ignicao
FROM telemetria.pontos
WHERE veiculo_id = (SELECT any(veiculo_id) FROM telemetria.pontos)
  AND ts BETWEEN (SELECT min(ts) FROM telemetria.pontos) AND (SELECT min(ts) FROM telemetria.pontos) + INTERVAL 1 HOUR
ORDER BY ts
LIMIT 5;

-- name: lacunas_de_sinal
-- Silêncios > 200 s em movimento (candidatos a jammer), com função de janela lagInFrame.
SELECT veiculo_id, ts_anterior, ts, dateDiff('second', ts_anterior, ts) AS lacuna_s, vel_anterior
FROM (
    SELECT veiculo_id, ts, velocidade_kmh,
           lagInFrame(ts) OVER w AS ts_anterior,
           lagInFrame(velocidade_kmh) OVER w AS vel_anterior,
           row_number() OVER w AS n
    FROM telemetria.pontos
    WINDOW w AS (PARTITION BY veiculo_id ORDER BY ts ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)
)
WHERE n > 1 AND dateDiff('second', ts_anterior, ts) > 200 AND vel_anterior > 20
ORDER BY lacuna_s DESC
LIMIT 10;

-- name: distancia_por_veiculo_dia
-- Km por veículo e dia com geoDistance (metros, elipsoide WGS84) entre pontos consecutivos.
SELECT veiculo_id, dia, round(sum(d) / 1000, 1) AS km
FROM (
    SELECT veiculo_id, toDate(ts, 'America/Sao_Paulo') AS dia,
           geoDistance(lagInFrame(lon) OVER w, lagInFrame(lat) OVER w, lon, lat) AS d,
           row_number() OVER w AS n
    FROM telemetria.pontos
    WINDOW w AS (PARTITION BY veiculo_id ORDER BY ts ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)
)
WHERE n > 1 AND d < 2000
GROUP BY veiculo_id, dia
ORDER BY km DESC
LIMIT 10;
