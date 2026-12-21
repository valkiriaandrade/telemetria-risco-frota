-- Consultas analíticas direto nos arquivos Parquet (sem banco de dados para instalar).
-- Rodar:  duckdb < sql/consultas_duckdb.sql      ou      python -m telemetria.consultas

-- 1) Volume e qualidade por dia: quantos pontos chegaram e quantos sobraram depois da limpeza
SELECT b.data,
       count(*)                                        AS pontos_bronze,
       count(*) FILTER (WHERE b.hdop > 5)              AS hdop_alto,
       round(avg(b.hdop), 2)                           AS hdop_medio
FROM read_parquet('data/bronze/telemetria/*/*.parquet', hive_partitioning = true) b
GROUP BY b.data ORDER BY b.data;

-- 2) Top 10 motoristas por risco, com o "porquê"
SELECT motorista_id, score_risco, faixa, round(km) AS km,
       round(freadas_100km, 1) AS freadas_100km, round(pct_tempo_excesso, 1) AS pct_excesso,
       round(pct_km_noturno, 1) AS pct_noturno
FROM read_parquet('data/gold/score_motoristas.parquet')
ORDER BY score_risco DESC LIMIT 10;

-- 3) Em que hora do dia acontecem os eventos bruscos? (hora local)
SELECT hour(timezone('America/Sao_Paulo', ts)) AS hora, tipo, count(*) AS eventos
FROM read_parquet('data/gold/eventos.parquet')
WHERE tipo IN ('freada_brusca', 'arrancada_brusca')
GROUP BY ALL ORDER BY hora, tipo;

-- 4) Excesso de velocidade por classe de via (onde o motorista mais passa do limite?)
SELECT limite_kmh, count(*) AS episodios, round(avg(velocidade_kmh - limite_kmh), 1) AS acima_kmh_medio,
       round(avg(duracao_s), 0) AS duracao_media_s
FROM read_parquet('data/gold/eventos.parquet')
WHERE tipo = 'excesso_velocidade'
GROUP BY limite_kmh ORDER BY limite_kmh;

-- 5) Zonas de risco publicáveis (exposição mínima e k-anonimato) com risco relativo
SELECT h3, round(km, 1) AS km, eventos, veiculos, round(taxa_eb_100km, 2) AS taxa_ajustada,
       round(risco_relativo, 1) AS x_media, nivel
FROM read_parquet('data/gold/zonas_h3.parquet')
WHERE publicavel ORDER BY taxa_eb_100km DESC LIMIT 15;

-- 6) Função de janela: tempo parado entre uma viagem e a próxima, por veículo
SELECT veiculo_id, viagem_id, inicio,
       date_diff('minute', lag(fim) OVER (PARTITION BY veiculo_id ORDER BY inicio), inicio) AS min_desde_ultima
FROM read_parquet('data/gold/viagens.parquet')
QUALIFY min_desde_ultima > 120
ORDER BY min_desde_ultima DESC LIMIT 10;

-- 7) Fila da central de monitoramento
SELECT ocorrencia_id, veiculo_id, primeiro_alerta, prioridade, tipos, round(deslocamento_max_m) AS desloc_m
FROM read_parquet('data/gold/ocorrencias_seguranca.parquet')
ORDER BY prioridade, primeiro_alerta;
