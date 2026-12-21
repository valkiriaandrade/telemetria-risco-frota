"""Parâmetros do pipeline. Tudo que é limiar de negócio fica aqui, num lugar só, para ser discutido e versionado."""
from dataclasses import dataclass, field
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "data"
RAW = DADOS / "raw"
BRONZE = DADOS / "bronze"
SILVER = DADOS / "silver"
GOLD = DADOS / "gold"
RELATORIO = RAIZ / "relatorio"

# Centro da área simulada (zona sul / centro expandido de São Paulo)
LAT0, LON0 = -23.585, -46.625
FUSO_LOCAL = "America/Sao_Paulo"


@dataclass(frozen=True)
class Limiares:
    # --- Limpeza (camada silver) ---
    hdop_max: float = 5.0                 # HDOP acima disso = posição pouco confiável
    vel_implicita_max_kmh: float = 180.0  # salto entre pontos acima disso = "teletransporte"
    bbox: tuple = (-24.2, -46.95, -23.2, -46.3)  # (lat_min, lon_min, lat_max, lon_max)
    janela_mediana: int = 3               # suavização de lat/lon (filtro de mediana)

    # --- Viagens e paradas (stay points) ---
    parada_raio_m: float = 120.0          # deslocamento máximo dentro de uma parada
    parada_min_s: int = 300               # parada só conta se durar pelo menos 5 min
    lacuna_max_s: int = 1800              # buraco de sinal maior que isso fecha a viagem

    # --- Eventos de condução ---
    freada_brusca_ms2: float = -3.5       # desaceleração (m/s²) que caracteriza frenagem brusca
    # Frenagem curta (~2 s) que começa no instante de uma amostra se divide entre dois intervalos
    # de 2 s e nenhum deles passa de -3,5. Regra extra: média dos dois intervalos <= -2,4 m/s²
    # e cada um <= -1,8 m/s². No gabarito: recall 64% -> 77% sem nenhum falso positivo.
    freada_brusca_4s_ms2: float = -2.4
    freada_brusca_parcial_ms2: float = -1.8
    arrancada_brusca_ms2: float = 3.2     # aceleração (m/s²) que caracteriza arrancada brusca
    vel_min_evento_kmh: float = 20.0      # ignora eventos em velocidade de manobra
    excesso_tolerancia: float = 0.10      # 10% acima do limite da via
    excesso_min_s: int = 6                # duração mínima de um episódio de excesso
    noite_ini_h: int = 22                 # condução noturna: 22h às 5h (hora local)
    noite_fim_h: int = 5

    # --- Zonas de risco (H3) ---
    h3_res: int = 9                       # ~0,1 km² por hexágono
    h3_min_exposicao_km: float = 5.0      # não publica hexágono com pouca exposição (ruído e LGPD)
    h3_min_veiculos: int = 3              # k-anonimato: pelo menos 3 veículos distintos no hexágono

    # --- DBSCAN de paradas ---
    dbscan_raio_m: float = 80.0
    dbscan_min_amostras: int = 5


LIMIARES = Limiares()

# Score de risco = 75% comportamento (o que o motorista controla) + 25% exposição
# (onde e quando ele roda). Cada indicador vira percentil na frota antes da soma.
PESOS_COMPORTAMENTO = {"freadas_100km": 0.40, "arrancadas_100km": 0.20, "pct_tempo_excesso": 0.40}
PESOS_EXPOSICAO = {"pct_km_noturno": 0.50, "pct_km_zona_risco": 0.50}
PESO_COMPORTAMENTO = 0.75
