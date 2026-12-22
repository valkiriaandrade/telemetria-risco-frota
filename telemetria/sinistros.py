"""
Validação do score contra sinistros: GLM de frequência (Poisson), severidade (Gama) e prêmio puro (Tweedie).

Por que uma carteira sintética? Sinistro é evento raro (da ordem de 1 a cada 10 veículos por ano). A frota
simulada do pipeline tem 15 veículos durante 10 dias: o número esperado de sinistros nela é praticamente
zero, então não há o que modelar. Uma seguradora valida o score na carteira inteira, com milhares de
veículos-ano de apólices e o histórico de sinistros de cada uma.

Para exercitar o método montamos essa carteira: os indicadores de telemetria de cada veículo-ano seguem a
distribuição medida no pipeline (médias, dispersões e correlações dos 15 motoristas, em escala log) e os
sinistros vêm de um processo conhecido (BETA_FREQ, BETA_SEV), com ruído de medição entre o que a
telemetria mede e o comportamento verdadeiro. Como a verdade é conhecida, dá para responder:
  * o GLM recupera os efeitos (razões de taxa) de cada indicador?
  * o score heurístico ordena bem quem sinistra mais por km? E o GLM, ordena melhor?
Isso valida o método, não os números: com sinistros reais, carteira_sintetica() dá lugar à tabela de
apólices x sinistros (uma linha por apólice, com km, indicadores, nº de sinistros e custo). O código
supõe 1 ano de exposição por linha; com apólices de vigência parcial, a exposição em anos precisa entrar
no modelo de frequência (alvo = sinistros/ano de exposição, sample_weight = anos).

Modelos (scikit-learn, ligação log):
  frequência  nº de sinistros ~ Poisson, variáveis = indicadores padronizados (escala log) + log(km/ano)
  severidade  custo médio por sinistro ~ Gama, só apólices com sinistro, peso = nº de sinistros
  prêmio puro custo total ~ Tweedie (p = 1,5): massa no zero + cauda contínua, num modelo só
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import GammaRegressor, PoissonRegressor, TweedieRegressor
from sklearn.metrics import d2_tweedie_score

from .score import pontuar

INDICADORES = ["freadas_100km", "arrancadas_100km", "pct_tempo_excesso", "pct_km_noturno", "pct_km_zona_risco"]

# Verdade da simulação: log da razão de taxas por 1 desvio-padrão do indicador (em escala log)
BETA_FREQ = {"freadas_100km": 0.30, "arrancadas_100km": 0.05, "pct_tempo_excesso": 0.20,
             "pct_km_noturno": 0.15, "pct_km_zona_risco": 0.10}
# Cenário de teste: a verdade discorda dos pesos do score (noite e zonas de risco pesam mais que freadas)
BETA_FREQ_ALTERNATIVO = {"freadas_100km": 0.05, "arrancadas_100km": 0.05, "pct_tempo_excesso": 0.10,
                         "pct_km_noturno": 0.30, "pct_km_zona_risco": 0.25}
BETA_SEV = {"pct_tempo_excesso": 0.20, "pct_km_noturno": 0.10}   # velocidade e noite agravam o custo
ELASTICIDADE_KM = 0.7     # dobrar a km multiplica a frequência por 2^0,7 = 1,6 (não por 2)
FREQ_BASE = 0.08          # sinistros por veículo-ano de um veículo médio com KM_REF km/ano
KM_REF = 20_000.0
CUSTO_BASE = 7_000.0      # R$ por sinistro (ordem de grandeza ilustrativa)
FORMA_GAMA = 1.5          # coeficiente de variação da severidade = 1/sqrt(1,5) = 0,82
RUIDO_MEDICAO = 0.3       # desvio, em desvios-padrão, entre o indicador medido e o comportamento real
POTENCIA_TWEEDIE = 1.5


def carteira_sintetica(frota: pd.DataFrame, n: int = 20_000, n_dias: int = 10, seed: int = 7,
                       beta_freq: dict | None = None) -> pd.DataFrame:
    """Veículos-ano com indicadores na distribuição da frota medida e sinistros de um processo conhecido."""
    rng = np.random.default_rng(seed)
    log_frota = np.log(frota[INDICADORES].astype(float).clip(lower=0.05))
    mu, dp = log_frota.mean().to_numpy(), log_frota.std().to_numpy()
    corr = log_frota.corr().to_numpy()
    corr = 0.5 * corr + 0.5 * np.eye(len(INDICADORES))     # 15 motoristas: encolhe as correlações
    z_real = rng.multivariate_normal(np.zeros(len(INDICADORES)), corr, n)
    z_medido = (z_real + rng.normal(0, RUIDO_MEDICAO, z_real.shape)) / np.sqrt(1 + RUIDO_MEDICAO ** 2)

    km_mediana = float(frota["km"].median()) / n_dias * 365 if "km" in frota else KM_REF
    km_ano = km_mediana * np.exp(rng.normal(0, 0.5, n))

    b_f = np.array([(beta_freq or BETA_FREQ).get(c, 0.0) for c in INDICADORES])
    b_s = np.array([BETA_SEV.get(c, 0.0) for c in INDICADORES])
    lam = FREQ_BASE * (km_ano / KM_REF) ** ELASTICIDADE_KM * np.exp(z_real @ b_f)
    sev = CUSTO_BASE * np.exp(z_real @ b_s)
    n_sin = rng.poisson(lam)
    custo = np.array([rng.gamma(FORMA_GAMA, s / FORMA_GAMA, k).sum() for k, s in zip(n_sin, sev)])

    df = pd.DataFrame(np.exp(mu + dp * z_medido), columns=INDICADORES)
    df.insert(0, "apolice", np.arange(n))
    df["km_ano"] = km_ano
    df["n_sinistros"] = n_sin
    df["custo"] = custo.round(2)
    df["freq_verdade"] = lam                       # só existe porque a carteira é simulada
    df["custo_esperado_verdade"] = lam * sev
    return df


def _matriz(df: pd.DataFrame, padrao: dict) -> np.ndarray:
    z = [(np.log(df[c].astype(float).clip(lower=0.05)) - padrao[c][0]) / padrao[c][1] for c in INDICADORES]
    return np.column_stack(z + [np.log(df["km_ano"] / KM_REF)])


def _gini(sinistros, previsto, exposicao):
    """Gini da curva de Lorenz ordenada do maior para o menor risco previsto (por unidade de exposição)."""
    o = np.argsort(-np.asarray(previsto), kind="stable")
    x = np.concatenate([[0], np.cumsum(np.asarray(exposicao)[o])]) / np.sum(exposicao)
    y = np.concatenate([[0], np.cumsum(np.asarray(sinistros)[o])]) / np.sum(sinistros)
    return float(2 * np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2) - 1)


class ModeloSinistros:
    """Três GLMs ajustados juntos, com a mesma padronização das variáveis."""

    def __init__(self, beta_freq_verdade: dict | None = None):
        self.verdade = beta_freq_verdade or BETA_FREQ
        self.padrao: dict = {}
        self.freq = PoissonRegressor(alpha=0.0, solver="newton-cholesky", max_iter=300)
        self.sev = GammaRegressor(alpha=0.0, solver="newton-cholesky", max_iter=300)
        self.tweedie = TweedieRegressor(power=POTENCIA_TWEEDIE, link="log", alpha=0.0,
                                        solver="newton-cholesky", max_iter=300)

    def ajustar(self, df: pd.DataFrame) -> "ModeloSinistros":
        for c in INDICADORES:
            v = np.log(df[c].astype(float).clip(lower=0.05))
            self.padrao[c] = (float(v.mean()), float(v.std()))
        X = _matriz(df, self.padrao)
        self.freq.fit(X, df["n_sinistros"])
        com = df["n_sinistros"] > 0
        self.sev.fit(X[com], df.loc[com, "custo"] / df.loc[com, "n_sinistros"],
                     sample_weight=df.loc[com, "n_sinistros"])
        self.tweedie.fit(X, df["custo"])
        return self

    def prever(self, df: pd.DataFrame) -> pd.DataFrame:
        X = _matriz(df, self.padrao)
        f, s = self.freq.predict(X), self.sev.predict(X)
        return pd.DataFrame({"freq_sinistro_ano": f, "custo_medio_sinistro": s, "premio_freq_x_sev": f * s,
                             "premio_tweedie": self.tweedie.predict(X)}, index=df.index)

    def coeficientes(self) -> pd.DataFrame:
        nomes = INDICADORES + ["log_km_ano"]
        verdade_f = [self.verdade.get(c, 0.0) for c in INDICADORES] + [ELASTICIDADE_KM]
        verdade_s = [BETA_SEV.get(c, 0.0) for c in INDICADORES] + [0.0]
        return pd.DataFrame({"variavel": nomes,
                             "beta_freq_verdade": verdade_f, "beta_freq_glm": self.freq.coef_.round(3),
                             "razao_taxas_glm": np.exp(self.freq.coef_).round(3),
                             "beta_sev_verdade": verdade_s, "beta_sev_glm": self.sev.coef_.round(3)})


def _decis(sinistros, km, previsto, n=10):
    q = pd.qcut(pd.Series(previsto).rank(method="first"), n, labels=False) + 1
    t = pd.DataFrame({"decil": q, "sin": np.asarray(sinistros), "km": np.asarray(km)}).groupby("decil").sum()
    return (1e5 * t["sin"] / t["km"]).round(3)   # sinistros por 100 mil km


def _comparar_no_cenario(frota, beta_freq, n, n_dias, seed, frac_treino=0.7):
    """Só a comparação de ordenação (Gini por km) score x GLM, para um cenário de verdade."""
    cart = pontuar(carteira_sintetica(frota, n=n, n_dias=n_dias, seed=seed, beta_freq=beta_freq))
    treino = cart.sample(frac=frac_treino, random_state=seed)
    teste = cart.drop(treino.index)
    p = ModeloSinistros(beta_freq).ajustar(treino).prever(teste)
    g = lambda prev: _gini(teste["n_sinistros"], prev, teste["km_ano"])
    gini = {"score_heuristico": g(teste["score_risco"]), "glm": g(p["freq_sinistro_ano"] / teste["km_ano"]),
            "verdade": g(teste["freq_verdade"] / teste["km_ano"])}
    return {"gini_por_km": {k: round(v, 3) for k, v in gini.items()},
            "pct_do_gini_possivel": {k: round(100 * gini[k] / gini["verdade"], 1) for k in ("score_heuristico", "glm")}}


def avaliar(frota: pd.DataFrame, n: int = 20_000, n_dias: int = 10, seed: int = 7, frac_treino: float = 0.7):
    """Ajusta os GLMs na carteira sintética, compara com o score heurístico e pontua os motoristas da frota.

    Devolve (resumo, tabela_motoristas, decis, coeficientes)."""
    cart = carteira_sintetica(frota, n=n, n_dias=n_dias, seed=seed)
    cart = pontuar(cart)                                    # score heurístico, com os mesmos pesos da frota
    treino = cart.sample(frac=frac_treino, random_state=seed)
    teste = cart.drop(treino.index)

    m = ModeloSinistros().ajustar(treino)
    p = m.prever(teste)
    taxa_glm_km = p["freq_sinistro_ano"] / teste["km_ano"]    # risco por km: comparação justa com o score
    g = lambda prev: _gini(teste["n_sinistros"], prev, teste["km_ano"])
    gini = {"score_heuristico": g(teste["score_risco"]), "glm": g(taxa_glm_km),
            "verdade": g(teste["freq_verdade"] / teste["km_ano"])}
    decis = pd.DataFrame({"score_heuristico": _decis(teste["n_sinistros"], teste["km_ano"], teste["score_risco"]),
                          "glm": _decis(teste["n_sinistros"], teste["km_ano"], taxa_glm_km)})
    coef = m.coeficientes()

    pesos_glm = coef.set_index("variavel")["beta_freq_glm"].reindex(
        ["freadas_100km", "arrancadas_100km", "pct_tempo_excesso"]).clip(lower=0)
    resumo = {
        "carteira": {"veiculos_ano": len(cart), "teste": len(teste), "sinistros": int(cart["n_sinistros"].sum()),
                     "frequencia_media": round(float(cart["n_sinistros"].mean()), 4),
                     "custo_medio_sinistro": round(float(cart["custo"].sum() / max(cart["n_sinistros"].sum(), 1)), 0),
                     "km_ano_mediana": round(float(cart["km_ano"].median()), 0)},
        "gini_por_km": {k: round(v, 3) for k, v in gini.items()},
        "pct_do_gini_possivel": {k: round(100 * gini[k] / gini["verdade"], 1) for k in ("score_heuristico", "glm")},
        "lift_decil_10_sobre_1": {c: round(float(decis[c].iloc[-1] / decis[c].iloc[0]), 2) for c in decis},
        "d2_deviance_teste": {
            "frequencia_poisson": round(float(d2_tweedie_score(teste["n_sinistros"], p["freq_sinistro_ano"], power=1)), 4),
            "premio_tweedie": round(float(d2_tweedie_score(teste["custo"], p["premio_tweedie"],
                                                           power=POTENCIA_TWEEDIE)), 4)},
        "elasticidade_km": {"verdade": ELASTICIDADE_KM, "glm": round(float(coef["beta_freq_glm"].iloc[-1]), 3)},
        "pesos_comportamento_sugeridos_pelo_glm": (pesos_glm / pesos_glm.sum()).round(2).to_dict(),
        "cenario_verdade_diferente_dos_pesos": _comparar_no_cenario(frota, BETA_FREQ_ALTERNATIVO, n, n_dias, seed,
                                                                     frac_treino),
    }

    # motoristas da frota: indicadores medidos no pipeline, km anualizada
    mot = frota.copy()
    mot["km_ano"] = mot["km"] / n_dias * 365
    mot = pd.concat([mot, m.prever(mot)], axis=1)
    mot["sinistros_por_10mil_km"] = 1e4 * mot["freq_sinistro_ano"] / mot["km_ano"]
    resumo["frota"] = {"spearman_score_x_glm_por_km": round(float(spearmanr(mot["score_risco"],
                                                                             mot["sinistros_por_10mil_km"])[0]), 3)}
    cols = ["motorista_id", "score_risco", "km_ano", "freq_sinistro_ano", "sinistros_por_10mil_km",
            "custo_medio_sinistro", "premio_freq_x_sev", "premio_tweedie"]
    mot = mot[cols].sort_values("sinistros_por_10mil_km", ascending=False).reset_index(drop=True)
    for c in cols[2:]:
        mot[c] = mot[c].round(4 if c in ("freq_sinistro_ano", "sinistros_por_10mil_km") else 2)
    return resumo, mot, decis.reset_index(), coef


def figura(decis: pd.DataFrame, coef: pd.DataFrame, resumo: dict, destino) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    x = decis["decil"].to_numpy()
    pct = resumo["pct_do_gini_possivel"]
    ax[0].bar(x - 0.2, decis["score_heuristico"], 0.4, color="#95a5a6",
              label=f"score atual ({pct['score_heuristico']:.0f}% do Gini possível)")
    ax[0].bar(x + 0.2, decis["glm"], 0.4, color="#2471a3", label=f"GLM Poisson ({pct['glm']:.0f}% do Gini possível)")
    ax[0].set_xticks(x)
    ax[0].set_xlabel("decil de risco previsto (1 = menor, 10 = maior)")
    ax[0].set_ylabel("sinistros observados por 100 mil km")
    ax[0].set_title("Quem o modelo aponta sinistra mais? (amostra de teste)")
    ax[0].legend(frameon=False, fontsize=8)

    c = coef.iloc[:-1]
    y = np.arange(len(c))
    ax[1].barh(y + 0.2, np.exp(c["beta_freq_verdade"]), 0.4, color="#bdc3c7", label="verdade da simulação")
    ax[1].barh(y - 0.2, c["razao_taxas_glm"], 0.4, color="#2471a3", label="estimado pelo GLM")
    ax[1].axvline(1, color="k", lw=0.8)
    ax[1].set_yticks(y, c["variavel"], fontsize=8)
    ax[1].set_xlim(0.8, max(1.45, float(c["razao_taxas_glm"].max()) + 0.05))
    ax[1].set_xlabel("razão de taxas por +1 desvio-padrão")
    ax[1].set_title("Efeito de cada indicador na frequência")
    ax[1].legend(frameon=False, fontsize=8, loc="upper right")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(destino, dpi=150); plt.close(fig)
