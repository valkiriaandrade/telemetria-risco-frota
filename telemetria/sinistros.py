"""
Validação do score contra sinistros: GLM de frequência (Poisson), severidade (Gama) e prêmio puro (Tweedie).

Por que uma carteira sintética? Sinistro é evento raro (da ordem de 1 a cada 10 veículos por ano). A frota
simulada do pipeline tem 15 veículos durante 10 dias: o número esperado de sinistros nela é praticamente
zero, então não há o que modelar. Uma seguradora valida o score na carteira inteira, com milhares de
veículos-ano de apólices e o histórico de sinistros de cada uma.

Para exercitar o método montamos essa carteira:
  * indicadores: cópula gaussiana sobre as distribuições medidas na frota. Cada indicador é "zero ou não"
    (a fração de zeros da frota) mais uma distribuição ajustada só nos valores positivos: lognormal para
    as taxas por 100 km e logit-normal para os percentuais, que assim ficam sempre entre 0 e 100. As correlações vêm dos postos (ranks) dos 15 motoristas, encolhidas pela metade;
  * comportamento real x medido: os sinistros dependem dos indicadores *reais*; o GLM só vê os
    *medidos*, que têm ruído (RUIDO_MEDICAO). Isso atenua um pouco os coeficientes estimados;
  * sinistros: Poisson com efeitos conhecidos (BETA_FREQ, ELASTICIDADE_KM); custo Gama (BETA_SEV).
Como a verdade é conhecida, dá para responder:
  * o GLM recupera os efeitos (razões de taxa) de cada indicador?
  * o score heurístico ordena bem quem sinistra mais por km? E o GLM, ordena melhor?
Isso valida o método, não os números, e nenhum sinistro real é usado. Com sinistros reais,
carteira_sintetica() dá lugar à tabela de apólices x sinistros (uma linha por apólice, com km, indicadores,
nº de sinistros e custo). O código supõe 1 ano de exposição por linha; com apólices de vigência parcial,
a exposição em anos precisa entrar no modelo de frequência (alvo = sinistros/ano, sample_weight = anos).

Modelos (scikit-learn, ligação log), variáveis = log(1 + indicador) padronizado + log(km/ano):
  frequência  nº de sinistros ~ Poisson
  severidade  custo médio por sinistro ~ Gama, só apólices com sinistro, peso = nº de sinistros
  prêmio puro custo total ~ Tweedie (p = 1,5): massa no zero + cauda contínua, num modelo só
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.linear_model import GammaRegressor, PoissonRegressor, TweedieRegressor
from sklearn.metrics import d2_tweedie_score

from .score import pontuar

INDICADORES = ["freadas_100km", "arrancadas_100km", "pct_tempo_excesso", "pct_km_noturno", "pct_km_zona_risco"]
COMPORTAMENTO = ["freadas_100km", "arrancadas_100km", "pct_tempo_excesso"]
PERCENTUAIS = [c for c in INDICADORES if c.startswith("pct_")]

# Verdade da simulação: log da razão de taxas por 1 desvio-padrão de log(1 + indicador real)
BETA_FREQ = {"freadas_100km": 0.30, "arrancadas_100km": 0.05, "pct_tempo_excesso": 0.20,
             "pct_km_noturno": 0.15, "pct_km_zona_risco": 0.10}
# Cenário de teste: a verdade discorda dos pesos do score (noite e zonas de risco pesam mais que freadas)
BETA_FREQ_ALTERNATIVO = {"freadas_100km": 0.05, "arrancadas_100km": 0.05, "pct_tempo_excesso": 0.10,
                         "pct_km_noturno": 0.30, "pct_km_zona_risco": 0.25}
BETA_SEV = {"pct_tempo_excesso": 0.20, "pct_km_noturno": 0.10}   # velocidade e noite agravam o custo
ELASTICIDADE_KM = 0.7     # dobrar a km multiplica a frequência por 2^0,7 = 1,6 (não por 2)
FREQ_BASE = 0.08          # sinistros por veículo-ano de um veículo médio com KM_REF km/ano
KM_REF = 20_000.0
DP_LOG_KM = 0.5           # dispersão da km anual entre veículos: metade roda entre 0,7x e 1,4x a mediana
CUSTO_BASE = 7_000.0      # R$ por sinistro (ordem de grandeza ilustrativa)
FORMA_GAMA = 1.5          # coeficiente de variação da severidade = 1/sqrt(1,5) = 0,82
RUIDO_MEDICAO = 0.3       # desvio, em desvios-padrão, entre o indicador medido e o comportamento real
ENCOLHE_CORR = 0.5        # 15 motoristas estimam mal as correlações: metade do caminho até zero
POTENCIA_TWEEDIE = 1.5
N_SEMENTES = 10           # repetições da carteira para medir a variação dos resultados


# ---------------------------------------------------------------------------------------------- carteira
def _para_normal(c, x):
    """Escala em que os valores positivos são aproximadamente normais: log (taxas) ou logit (percentuais)."""
    if c in PERCENTUAIS:
        p = np.clip(x / 100, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    return np.log(x)


def _de_normal(c, y):
    return 100 / (1 + np.exp(-y)) if c in PERCENTUAIS else np.exp(y)


def _marginais(frota: pd.DataFrame) -> dict:
    """Por indicador: fração de zeros e normal (média, desvio) dos positivos na escala log ou logit."""
    m = {}
    for c in INDICADORES:
        v = frota[c].astype(float).to_numpy()
        pos = _para_normal(c, v[v > 1e-9])
        dp = float(pos.std(ddof=1)) if len(pos) >= 3 else 0.5
        m[c] = (1 - len(pos) / len(v), float(pos.mean()) if len(pos) else 0.0, max(dp, 0.05))
    return m


def _da_copula(z: np.ndarray, marg: dict) -> pd.DataFrame:
    """Normal padrão -> valor do indicador (zero com a probabilidade observada, senão a parte positiva)."""
    u = norm.cdf(z)
    out = {}
    for j, c in enumerate(INDICADORES):
        p0, mu, dp = marg[c]
        u_pos = np.clip((u[:, j] - p0) / max(1 - p0, 1e-9), 1e-9, 1 - 1e-9)
        out[c] = np.where(u[:, j] <= p0, 0.0, _de_normal(c, mu + dp * norm.ppf(u_pos)))
    return pd.DataFrame(out)


def _correlacao_postos(frota: pd.DataFrame) -> np.ndarray:
    r = frota[INDICADORES].rank(method="average")
    escores = norm.ppf((r - 0.5) / len(frota))
    corr = np.nan_to_num(np.corrcoef(escores, rowvar=False))
    np.fill_diagonal(corr, 1.0)
    return (1 - ENCOLHE_CORR) * corr + ENCOLHE_CORR * np.eye(len(INDICADORES))


def _variaveis(x: pd.DataFrame, padrao: dict) -> np.ndarray:
    """log(1 + indicador) padronizado: aceita zeros e comprime a cauda."""
    return np.column_stack([(np.log1p(x[c].astype(float)) - padrao[c][0]) / padrao[c][1] for c in INDICADORES])


def _padronizacao(x: pd.DataFrame) -> dict:
    return {c: (float(np.log1p(x[c]).mean()), float(np.log1p(x[c]).std()) or 1.0) for c in INDICADORES}


def carteira_sintetica(frota: pd.DataFrame, n: int = 20_000, n_dias: int = 10, seed: int = 7,
                       beta_freq: dict | None = None) -> pd.DataFrame:
    """Veículos-ano com indicadores na distribuição da frota medida e sinistros de um processo conhecido."""
    rng = np.random.default_rng(seed)
    marg = _marginais(frota)
    z_real = rng.multivariate_normal(np.zeros(len(INDICADORES)), _correlacao_postos(frota), n)
    z_medido = (z_real + rng.normal(0, RUIDO_MEDICAO, z_real.shape)) / np.sqrt(1 + RUIDO_MEDICAO ** 2)
    real, medido = _da_copula(z_real, marg), _da_copula(z_medido, marg)

    km_mediana = float(frota["km"].median()) / n_dias * 365 if "km" in frota else KM_REF
    km_ano = km_mediana * np.exp(rng.normal(0, DP_LOG_KM, n))

    v_real = _variaveis(real, _padronizacao(real))
    b_f = np.array([(beta_freq or BETA_FREQ).get(c, 0.0) for c in INDICADORES])
    b_s = np.array([BETA_SEV.get(c, 0.0) for c in INDICADORES])
    risco_comport = np.exp(v_real @ b_f)
    lam = FREQ_BASE * (km_ano / KM_REF) ** ELASTICIDADE_KM * risco_comport
    sev = CUSTO_BASE * np.exp(v_real @ b_s)
    n_sin = rng.poisson(lam)
    custo = np.array([rng.gamma(FORMA_GAMA, s / FORMA_GAMA, k).sum() for k, s in zip(n_sin, sev)])

    df = medido
    df.insert(0, "apolice", np.arange(n))
    df["km_ano"] = km_ano
    df["n_sinistros"] = n_sin
    df["custo"] = custo.round(2)
    df["freq_verdade"] = lam                        # só existem porque a carteira é simulada
    df["risco_comport_verdade"] = risco_comport     # parte da frequência que vem do comportamento
    df["custo_esperado_verdade"] = lam * sev
    return df


# ---------------------------------------------------------------------------------------------- métricas
def _gini(sinistros, previsto, exposicao) -> float:
    """Gini da curva de Lorenz, do maior para o menor risco previsto, com exposição como eixo x.

    Previsões empatadas formam um único passo da curva (média do grupo), então a ordem das linhas
    dentro de um empate não muda o resultado."""
    t = (pd.DataFrame({"p": np.asarray(previsto, float), "s": np.asarray(sinistros, float),
                       "e": np.asarray(exposicao, float)})
         .groupby("p", sort=True)[["s", "e"]].sum().iloc[::-1])
    if t["s"].sum() <= 0:
        return float("nan")
    x = np.concatenate([[0], t["e"].cumsum()]) / t["e"].sum()
    y = np.concatenate([[0], t["s"].cumsum()]) / t["s"].sum()
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1])) - 1)


def _decis(sinistros, km, previsto, n=10) -> pd.Series:
    """Sinistros por 100 mil km em decis de exposição igual (cada decil soma 10% da km)."""
    t = pd.DataFrame({"p": np.asarray(previsto, float), "s": np.asarray(sinistros, float),
                      "km": np.asarray(km, float)}).sort_values("p", kind="stable")
    frac = (t["km"].cumsum() - t["km"] / 2) / t["km"].sum()
    t["decil"] = np.minimum((frac * n).astype(int) + 1, n)
    g = t.groupby("decil")[["s", "km"]].sum()
    return (1e5 * g["s"] / g["km"]).round(3)


# ---------------------------------------------------------------------------------------------- modelos
class ModeloSinistros:
    """Três GLMs ajustados juntos, com a mesma padronização das variáveis."""

    def __init__(self, beta_freq_verdade: dict | None = None):
        self.verdade = beta_freq_verdade or BETA_FREQ
        self.padrao: dict = {}
        self.freq = PoissonRegressor(alpha=0.0, solver="newton-cholesky", max_iter=300)
        self.sev = GammaRegressor(alpha=0.0, solver="newton-cholesky", max_iter=300)
        self.tweedie = TweedieRegressor(power=POTENCIA_TWEEDIE, link="log", alpha=0.0,
                                        solver="newton-cholesky", max_iter=300)

    def _matriz(self, df: pd.DataFrame) -> np.ndarray:
        return np.column_stack([_variaveis(df, self.padrao), np.log(df["km_ano"] / KM_REF)])

    def ajustar(self, df: pd.DataFrame) -> "ModeloSinistros":
        com = df["n_sinistros"] > 0
        if com.sum() < 30:
            raise ValueError(f"carteira com {int(com.sum())} apólices com sinistro: poucas para ajustar a severidade")
        self.padrao = _padronizacao(df)
        X = self._matriz(df)
        self.freq.fit(X, df["n_sinistros"])
        self.sev.fit(X[com.to_numpy()], df.loc[com, "custo"] / df.loc[com, "n_sinistros"],
                     sample_weight=df.loc[com, "n_sinistros"])
        self.tweedie.fit(X, df["custo"])
        return self

    def risco_comportamento(self, df: pd.DataFrame) -> np.ndarray:
        """Parte da frequência prevista que vem só dos indicadores (sem o efeito da km)."""
        return np.exp(_variaveis(df, self.padrao) @ self.freq.coef_[:len(INDICADORES)])

    def prever(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self._matriz(df)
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


def _rodada(frota, beta_freq, n, n_dias, seed, frac_treino=0.7) -> dict:
    """Uma carteira: divide treino/teste, ajusta os GLMs e compara a ordenação com o score."""
    cart = pontuar(carteira_sintetica(frota, n=n, n_dias=n_dias, seed=seed, beta_freq=beta_freq))
    treino = cart.sample(frac=frac_treino, random_state=seed)
    teste = cart.drop(treino.index)
    m = ModeloSinistros(beta_freq).ajustar(treino)
    # Comparação justa com o score: só o comportamento, por km (o score não usa a km)
    previsores = {"score_heuristico": teste["score_risco"].to_numpy(), "glm": m.risco_comportamento(teste),
                  "verdade": teste["risco_comport_verdade"].to_numpy()}
    gini = {k: _gini(teste["n_sinistros"], v, teste["km_ano"]) for k, v in previsores.items()}
    return {"cart": cart, "teste": teste, "modelo": m, "previsores": previsores, "gini": gini,
            "pct": {k: 100 * gini[k] / gini["verdade"] for k in ("score_heuristico", "glm")}}


def _media_dp(valores) -> dict:
    v = np.asarray(valores, float)
    return {"media": round(float(v.mean()), 1), "dp": round(float(v.std(ddof=1)), 1)}


def avaliar(frota: pd.DataFrame, n: int = 20_000, n_dias: int = 10, seed: int = 7, frac_treino: float = 0.7,
            n_sementes: int = N_SEMENTES):
    """Ajusta os GLMs na carteira sintética, compara com o score heurístico e pontua os motoristas da frota.

    Devolve (resumo, tabela_motoristas, decis, coeficientes)."""
    r = _rodada(frota, None, n, n_dias, seed, frac_treino)
    cart, teste, m = r["cart"], r["teste"], r["modelo"]
    p = m.prever(teste)
    decis = pd.DataFrame({k: _decis(teste["n_sinistros"], teste["km_ano"], r["previsores"][k])
                          for k in ("score_heuristico", "glm")})
    coef = m.coeficientes()

    pesos = coef.set_index("variavel")["beta_freq_glm"].reindex(COMPORTAMENTO).clip(lower=0)
    pesos_sugeridos = (pesos / pesos.sum()).round(2).to_dict() if pesos.sum() > 0 else None
    alt = _rodada(frota, BETA_FREQ_ALTERNATIVO, n, n_dias, seed, frac_treino)
    sementes = range(1, n_sementes + 1)
    rep = {nome: [_rodada(frota, beta, n, n_dias, s, frac_treino)["pct"] for s in sementes]
           for nome, beta in (("principal", None), ("verdade_diferente_dos_pesos", BETA_FREQ_ALTERNATIVO))}

    resumo = {
        "carteira": {"veiculos_ano": len(cart), "teste": len(teste), "sinistros": int(cart["n_sinistros"].sum()),
                     "frequencia_media": round(float(cart["n_sinistros"].mean()), 4),
                     "custo_medio_sinistro": round(float(cart["custo"].sum() / max(cart["n_sinistros"].sum(), 1)), 0),
                     "km_ano_mediana": round(float(cart["km_ano"].median()), 0),
                     "pct_zeros": {c: round(100 * float((cart[c] == 0).mean()), 1) for c in PERCENTUAIS}},
        "gini_por_km_comportamento": {k: round(v, 3) for k, v in r["gini"].items()},
        "pct_do_gini_possivel": {k: round(v, 1) for k, v in r["pct"].items()},
        "lift_decil_10_sobre_1": {c: round(float(decis[c].iloc[-1] / decis[c].iloc[0]), 2) for c in decis},
        "d2_deviance_teste": {
            "frequencia_poisson": round(float(d2_tweedie_score(teste["n_sinistros"], p["freq_sinistro_ano"], power=1)), 4),
            "premio_tweedie": round(float(d2_tweedie_score(teste["custo"], p["premio_tweedie"],
                                                           power=POTENCIA_TWEEDIE)), 4)},
        "elasticidade_km": {"verdade": ELASTICIDADE_KM, "glm": round(float(coef["beta_freq_glm"].iloc[-1]), 3)},
        "atenuacao_esperada_pelo_ruido": round(1 / np.sqrt(1 + RUIDO_MEDICAO ** 2), 3),
        "pesos_comportamento_sugeridos_pelo_glm": pesos_sugeridos,
        "cenario_verdade_diferente_dos_pesos": {"pct_do_gini_possivel": {k: round(v, 1) for k, v in alt["pct"].items()}},
        f"pct_do_gini_possivel_em_{n_sementes}_sementes": {
            nome: {k: _media_dp([x[k] for x in lst]) for k in ("score_heuristico", "glm")} for nome, lst in rep.items()},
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
    from .mapas import plt   # backend Agg e fontes das figuras do relatório

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    x = decis["decil"].to_numpy()
    pct = resumo["pct_do_gini_possivel"]
    ax[0].bar(x - 0.2, decis["score_heuristico"], 0.4, color="#95a5a6",
              label=f"score atual ({pct['score_heuristico']:.0f}% do Gini possível)")
    ax[0].bar(x + 0.2, decis["glm"], 0.4, color="#2471a3", label=f"GLM Poisson ({pct['glm']:.0f}% do Gini possível)")
    ax[0].set_xticks(x)
    ax[0].set_xlabel("decil de risco previsto, cada um com 10% da km\n(1 = menor, 10 = maior)")
    ax[0].set_ylabel("sinistros observados\npor 100 mil km")
    ax[0].set_title("Quem o modelo aponta sinistra mais? (amostra de teste)")
    ax[0].set_ylim(0, 1.4 * decis[["score_heuristico", "glm"]].to_numpy().max())   # folga para a legenda
    ax[0].legend(frameon=False, loc="upper left")

    c = coef.iloc[:-1]
    y = np.arange(len(c))
    ax[1].barh(y + 0.2, np.exp(c["beta_freq_verdade"]), 0.4, color="#bdc3c7", label="verdade da simulação")
    ax[1].barh(y - 0.2, c["razao_taxas_glm"], 0.4, color="#2471a3", label="estimado pelo GLM")
    ax[1].axvline(1, color="k", lw=0.8)
    ax[1].set_yticks(y, c["variavel"])
    ax[1].set_xlim(0.8, max(1.45, float(c["razao_taxas_glm"].max()) + 0.05))
    ax[1].set_xlabel("razão de taxas por +1 desvio-padrão")
    ax[1].set_title("Efeito de cada indicador na frequência")
    ax[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)  # fora das barras
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(destino, dpi=150); plt.close(fig)
