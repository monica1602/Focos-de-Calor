"""Métodos de harmonização MODIS -> VIIRS S-NPP e validação por blocos de anos.

A unidade harmonizada é "detecções equivalentes VIIRS S-NPP (375 m)": uma estimativa estatística de quantas
detecções o VIIRS S-NPP teria registrado no mês, dado o que o MODIS registrou. Não é equivalência física
entre sensores nem contagem de incêndios.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

ALFA_ENCOLHIMENTO = 200.0  # pseudo-contagem MODIS que puxa o fator mensal para o fator global

METODOS = {
    "sem": "Sem harmonização (MODIS bruto)",
    "global": "A/B · Fator global da região",
    "mensal": "B · Fator por mês com encolhimento (recomendado)",
    "loglog": "C · Regressão log-log",
    "ml": "D · Gradient Boosting (Poisson)",
}


def pares_sobreposicao(serie: pd.DataFrame) -> pd.DataFrame:
    """Meses em que os dois sensores têm cobertura completa (período de sobreposição)."""
    p = serie[serie["modis_valido"] & serie["viirs_valido"]].copy()
    p["mes"] = p.index.month
    p["ano"] = p.index.year
    return p


def _features(df: pd.DataFrame) -> np.ndarray:
    m = df.index.month.to_numpy()
    return np.column_stack(
        [
            np.log1p(df["modis"].to_numpy()),
            np.sin(2 * np.pi * m / 12),
            np.cos(2 * np.pi * m / 12),
            df["modis_frac_alta"].fillna(0).to_numpy(),
            np.log1p(df["modis_frp_medio"].fillna(0).to_numpy()),
        ]
    )


@dataclass
class Modelo:
    metodo: str
    params: dict

    def prever(self, df: pd.DataFrame) -> np.ndarray:
        m = df["modis"].to_numpy(dtype=float)
        if self.metodo == "sem":
            return m
        if self.metodo == "global":
            return m * self.params["k"]
        if self.metodo == "mensal":
            k = np.array([self.params["k_mes"].get(mm, self.params["k"]) for mm in df.index.month])
            return m * k
        if self.metodo == "loglog":
            a, b, smear = self.params["a"], self.params["b"], self.params["smear"]
            return np.clip(np.exp(a + b * np.log1p(m)) * smear - 1, 0, None)
        if self.metodo == "ml":
            if self.params["gbm"] is None:
                return m * self.params["k"]
            pred = self.params["gbm"].predict(_features(df))
            return np.where(np.isnan(m), np.nan, np.clip(pred, 0, None))
        raise ValueError(self.metodo)


def ajustar(pares: pd.DataFrame, metodo: str) -> Modelo:
    sm, sv = pares["modis"].sum(), pares["viirs"].sum()
    k = float(sv / sm) if sm > 0 else (1.0 if sv == 0 else np.nan)
    if metodo in ("sem", "global"):
        return Modelo(metodo, {"k": k})
    if metodo == "mensal":
        g = pares.groupby("mes")[["modis", "viirs"]].sum()
        k_mes = ((g["viirs"] + ALFA_ENCOLHIMENTO * k) / (g["modis"] + ALFA_ENCOLHIMENTO)).to_dict()
        return Modelo(metodo, {"k": k, "k_mes": k_mes})
    if metodo == "loglog":
        x, y = np.log1p(pares["modis"]), np.log1p(pares["viirs"])
        if len(pares) < 3 or x.std() == 0:
            return Modelo("loglog", {"a": np.log(k) if k > 0 else 0.0, "b": 1.0, "smear": 1.0})
        b, a = np.polyfit(x, y, 1)
        smear = float(np.mean(np.exp(y - (a + b * x))))  # correção de Duan para retransformação
        return Modelo(metodo, {"a": float(a), "b": float(b), "smear": smear})
    if metodo == "ml":
        from sklearn.ensemble import HistGradientBoostingRegressor

        if len(pares) < 24 or pares["viirs"].sum() == 0:
            return Modelo(metodo, {"gbm": None, "k": k})
        gbm = HistGradientBoostingRegressor(
            loss="poisson", max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=8, random_state=0
        )
        gbm.fit(_features(pares), pares["viirs"].to_numpy())
        return Modelo(metodo, {"gbm": gbm, "k": k})
    raise ValueError(metodo)


def metricas(obs: np.ndarray, pred: np.ndarray) -> dict:
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    ok = ~(np.isnan(obs) | np.isnan(pred))
    obs, pred = obs[ok], pred[ok]
    if len(obs) == 0:
        return {k: np.nan for k in ("MAE", "RMSE", "Viés", "Viés %", "r (log)", "n")}
    err = pred - obs
    r = stats.pearsonr(np.log1p(obs), np.log1p(pred))[0] if len(obs) > 2 and np.std(pred) > 0 else np.nan
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "Viés": float(np.mean(err)),
        "Viés %": float(100 * (pred.sum() / obs.sum() - 1)) if obs.sum() > 0 else np.nan,
        "r (log)": float(r),
        "n": int(len(obs)),
    }


def validacao_por_ano(pares: pd.DataFrame, metodo: str) -> pd.DataFrame:
    """Validação cruzada deixando um ano inteiro de fora (evita vazamento temporal dentro do ano)."""
    saidas = []
    for ano in sorted(pares["ano"].unique()):
        treino, teste = pares[pares["ano"] != ano], pares[pares["ano"] == ano]
        if treino.empty:
            continue
        pred = ajustar(treino, metodo).prever(teste)
        saidas.append(teste[["ano", "mes", "modis", "viirs"]].assign(previsto=pred))
    return pd.concat(saidas) if saidas else pd.DataFrame(columns=["ano", "mes", "modis", "viirs", "previsto"])


def validacao_temporal(pares: pd.DataFrame, metodo: str, ano_corte: int = 2018) -> pd.DataFrame:
    """Treina nos anos até ano_corte e testa nos anos seguintes (validação para frente)."""
    treino, teste = pares[pares["ano"] <= ano_corte], pares[pares["ano"] > ano_corte]
    if treino.empty or teste.empty:
        return pd.DataFrame(columns=["ano", "mes", "modis", "viirs", "previsto"])
    pred = ajustar(treino, metodo).prever(teste)
    return teste[["ano", "mes", "modis", "viirs"]].assign(previsto=pred)


def comparar_metodos(pares: pd.DataFrame, metodos=tuple(METODOS)) -> pd.DataFrame:
    linhas = []
    for m in metodos:
        cv = validacao_por_ano(pares, m)
        fw = validacao_temporal(pares, m)
        met = metricas(cv["viirs"], cv["previsto"])
        completos = cv.groupby("ano")["mes"].transform("nunique") == 12
        anual = cv[completos].groupby("ano")[["viirs", "previsto"]].sum()
        anual = anual[anual["viirs"] > 0]
        erro_anual = (100 * (anual["previsto"] / anual["viirs"] - 1)).abs() if len(anual) else pd.Series(dtype=float)
        linhas.append(
            {
                "Método": METODOS[m],
                "codigo": m,
                **met,
                "Erro anual mediano %": float(erro_anual.median()) if len(erro_anual) else np.nan,
                "Viés % (treino ≤2018, teste >2018)": metricas(fw["viirs"], fw["previsto"])["Viés %"],
            }
        )
    return pd.DataFrame(linhas)


def vies_por_atividade(cv: pd.DataFrame) -> pd.DataFrame:
    """Viés relativo por tercil de atividade observada: detecta correção excessiva em meses fracos ou fortes."""
    if len(cv) < 6:
        return pd.DataFrame()
    cv = cv.copy()
    cv["faixa"] = pd.qcut(cv["viirs"].rank(method="first"), 3, labels=["Baixa", "Média", "Alta"])
    g = cv.groupby("faixa", observed=True).agg(obs=("viirs", "sum"), prev=("previsto", "sum"), n=("viirs", "size"))
    g["Viés %"] = 100 * (g["prev"] / g["obs"] - 1)
    return g.reset_index()


def residuos_log(cv: pd.DataFrame) -> np.ndarray:
    res = np.log((cv["viirs"].to_numpy(float) + 1) / (cv["previsto"].to_numpy(float) + 1))
    return res[np.isfinite(res)]


def fator_por_ano(pares: pd.DataFrame) -> pd.DataFrame:
    """Razão VIIRS/MODIS por ano e tendência de Theil-Sen (estabilidade temporal do fator)."""
    g = pares.groupby("ano")[["modis", "viirs"]].sum()
    g = g[g["modis"] > 0]
    g["razao"] = g["viirs"] / g["modis"]
    return g.reset_index()


def tendencia_fator(fa: pd.DataFrame) -> dict:
    if len(fa) < 4:
        return {"inclinacao": np.nan, "p": np.nan}
    slope, inter, lo, hi = stats.theilslopes(fa["razao"], fa["ano"])
    tau, p = stats.kendalltau(fa["ano"], fa["razao"])
    return {"inclinacao": float(slope), "ic_inf": float(lo), "ic_sup": float(hi), "tau": float(tau), "p": float(p)}


def bootstrap_fator_mensal(pares: pd.DataFrame, n: int = 300, semente: int = 0) -> pd.DataFrame:
    """Intervalo de 90% do fator mensal reamostrando anos inteiros (bootstrap em blocos anuais)."""
    rng = np.random.default_rng(semente)
    anos = pares["ano"].unique()
    porano = {a: pares[pares["ano"] == a] for a in anos}
    amostras = []
    for _ in range(n):
        esc = rng.choice(anos, size=len(anos), replace=True)
        amostra = pd.concat([porano[a] for a in esc])
        mod = ajustar(amostra, "mensal")
        amostras.append([mod.params["k_mes"].get(m, mod.params["k"]) for m in range(1, 13)])
    arr = np.array(amostras)
    base = ajustar(pares, "mensal")
    return pd.DataFrame(
        {
            "mes": range(1, 13),
            "fator": [base.params["k_mes"].get(m, base.params["k"]) for m in range(1, 13)],
            "p05": np.nanpercentile(arr, 5, axis=0),
            "p95": np.nanpercentile(arr, 95, axis=0),
        }
    )


def serie_harmonizada(serie: pd.DataFrame, metodo: str = "mensal") -> tuple[pd.DataFrame, dict]:
    """Série contínua em detecções equivalentes VIIRS.

    - Meses com VIIRS válido: valor observado do VIIRS (nunca somado ao MODIS, evitando dupla contagem).
    - Meses só com MODIS válido: estimativa harmonizada com intervalo de 90% tirado dos resíduos da
      validação deixando um ano de fora.
    - Meses sem cobertura suficiente: sem dados (NaN), diferente de zero.
    """
    pares = pares_sobreposicao(serie)
    info = {"metodo": metodo, "n_pares": len(pares)}
    out = pd.DataFrame(index=serie.index)
    out["modis"] = serie["modis"]
    out["viirs"] = serie["viirs"]
    out["valor"] = np.nan
    out["inf"] = np.nan
    out["sup"] = np.nan
    out["fonte"] = "Sem dados"
    if len(pares) == 0:
        info["aviso"] = "Sem período de sobreposição: não é possível harmonizar esta região."
        return out, info
    modelo = ajustar(pares, metodo)
    cv = validacao_por_ano(pares, metodo)
    def quantis(sub):
        res = residuos_log(sub) if len(sub) else np.array([])
        return np.percentile(res, [5, 95]) if len(res) else None

    # Quantis condicionais: meses com previsão zero e com previsão positiva têm erros muito diferentes.
    # Grupo sem evidência de validação usa os resíduos de todos os meses; sem nenhum resíduo, sem intervalo.
    sem_evidencia = np.array([np.nan, np.nan])
    q_todos = quantis(cv)
    q_todos = sem_evidencia if q_todos is None else q_todos
    prev = cv["previsto"] if len(cv) else pd.Series(dtype=float)
    q_pos = quantis(cv[prev > 0]) if len(cv) else None
    q_zero = quantis(cv[prev <= 0]) if len(cv) else None
    q_pos = q_todos if q_pos is None else q_pos
    q_zero = q_todos if q_zero is None else q_zero
    info.update({"q05": float(q_pos[0]), "q95": float(q_pos[1]), "modelo": modelo})
    if not np.isfinite(modelo.params.get("k", 1.0)):
        info["aviso"] = "O MODIS não registrou focos na sobreposição: não há como calibrar as estimativas anteriores ao VIIRS."
    so_modis = serie["modis_valido"] & ~serie["viirs_valido"]
    if so_modis.any():
        pred = np.asarray(modelo.prever(serie[so_modis]), float)
        q05 = np.where(pred > 0, q_pos[0], q_zero[0])
        q95 = np.where(pred > 0, q_pos[1], q_zero[1])
        ok = np.isfinite(pred)
        idx = serie.index[so_modis][ok]
        out.loc[idx, "valor"] = pred[ok]
        out.loc[idx, "inf"] = np.clip((pred[ok] + 1) * np.exp(q05[ok]) - 1, 0, None)
        out.loc[idx, "sup"] = np.clip((pred[ok] + 1) * np.exp(q95[ok]) - 1, out.loc[idx, "inf"], None)
        out.loc[idx, "fonte"] = "MODIS harmonizado"
    v = serie["viirs_valido"]
    out.loc[v, ["valor", "inf", "sup"]] = np.repeat(serie.loc[v, "viirs"].to_numpy()[:, None], 3, axis=1)
    out.loc[v, "fonte"] = "VIIRS observado"
    return out, info


def sensibilidade_grade(sens: pd.DataFrame) -> pd.DataFrame:
    """Concordância espacial Aqua x S-NPP por tamanho de célula e janela temporal."""
    linhas = []
    for passo, g in sens.groupby("passo"):
        for janela, chave in (("Mensal", ["ano", "mes", "lat", "lon"]), ("Anual", ["ano", "lat", "lon"])):
            c = g.groupby(chave)[["Aqua", "S-NPP"]].sum()
            ambos = ((c["Aqua"] > 0) & (c["S-NPP"] > 0)).sum()
            so_v = ((c["Aqua"] == 0) & (c["S-NPP"] > 0)).sum()
            so_m = ((c["Aqua"] > 0) & (c["S-NPP"] == 0)).sum()
            r = stats.spearmanr(c["Aqua"], c["S-NPP"])[0]
            linhas.append(
                {
                    "Célula (graus)": passo,
                    "Janela": janela,
                    "Células com fogo": int(len(c)),
                    "Só VIIRS detecta %": 100 * so_v / len(c),
                    "Só MODIS detecta %": 100 * so_m / len(c),
                    "Ambos detectam %": 100 * ambos / len(c),
                    "Correlação de Spearman": float(r),
                    "Razão VIIRS/MODIS": float(c["S-NPP"].sum() / c["Aqua"].sum()),
                }
            )
    return pd.DataFrame(linhas)
