"""Indicadores estatísticos sobre a série harmonizada (climatologia, anomalias, tendência, sazonalidade)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

MESES = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
MESES_LONGOS = [
    "janeiro", "fevereiro", "março", "abril", "maio", "junho",
    "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
]
CLASSES = [
    (90, "Muito acima", "▲▲"),
    (75, "Acima", "▲"),
    (25, "Normal", "●"),
    (10, "Abaixo", "▼"),
    (-1, "Muito abaixo", "▼▼"),
]
ATIVIDADE_MINIMA = 10  # mediana mensal abaixo disso: anomalia percentual pouco confiável


def classe_percentil(p: float) -> tuple[str, str]:
    if p is None or np.isnan(p):
        return "Sem dados", "○"
    for lim, nome, simb in CLASSES:
        if p >= lim:
            return nome, simb
    return CLASSES[-1][1], CLASSES[-1][2]


def percentil_empirico(valor: float, referencia: np.ndarray) -> float:
    ref = referencia[~np.isnan(referencia)]
    if len(ref) == 0 or np.isnan(valor):
        return np.nan
    return float(100 * (np.sum(ref < valor) + 0.5 * np.sum(ref == valor)) / len(ref))


def tabela_mensal(harm: pd.DataFrame, ref_ini: int, ref_fim: int, area_km2: float | None = None) -> pd.DataFrame:
    """Uma linha por mês com anomalias calculadas contra os mesmos meses do período de referência.

    O próprio ano é excluído da referência ao calcular seu percentil (evita autoinfluência).
    """
    df = harm.copy()
    df["ano"] = df.index.year
    df["mes"] = df.index.month
    ref = df[(df["ano"] >= ref_ini) & (df["ano"] <= ref_fim)]
    linhas = []
    for periodo, r in df.iterrows():
        refm = ref[(ref["mes"] == r["mes"]) & (ref["ano"] != r["ano"])]["valor"].to_numpy(dtype=float)
        refm = refm[~np.isnan(refm)]
        media = float(np.mean(refm)) if len(refm) else np.nan
        mediana = float(np.median(refm)) if len(refm) else np.nan
        dp = float(np.std(refm, ddof=1)) if len(refm) > 1 else np.nan
        p = percentil_empirico(r["valor"], refm)
        pi = percentil_empirico(r["inf"], refm)
        ps = percentil_empirico(r["sup"], refm)
        cl, simb = classe_percentil(p)
        incerta = r["fonte"] == "MODIS harmonizado" and classe_percentil(pi)[0] != classe_percentil(ps)[0]
        logref = np.log1p(refm)
        z = (np.log1p(r["valor"]) - logref.mean()) / logref.std(ddof=1) if len(refm) > 2 and logref.std(ddof=1) > 0 else np.nan
        linhas.append(
            {
                "periodo": periodo,
                "ano": r["ano"],
                "mes": r["mes"],
                "valor": r["valor"],
                "inf": r["inf"],
                "sup": r["sup"],
                "fonte": r["fonte"],
                "media_ref": media,
                "mediana_ref": mediana,
                "dp_ref": dp,
                "anomalia": r["valor"] - media if not np.isnan(media) else np.nan,
                "anomalia_pct": 100 * (r["valor"] / media - 1) if media and media > 0 else np.nan,
                "z_log": float(z) if not np.isnan(z) else np.nan,
                "percentil": p,
                "classe": cl,
                "simbolo": simb,
                "classe_incerta": bool(incerta),
                "baixa_atividade": bool(not np.isnan(mediana) and mediana < ATIVIDADE_MINIMA),
                "densidade": (1000 * r["valor"] / area_km2) if area_km2 else np.nan,
            }
        )
    return pd.DataFrame(linhas)


def totais_anuais(harm: pd.DataFrame) -> pd.DataFrame:
    """Totais anuais apenas para anos com os 12 meses disponíveis."""
    df = harm.copy()
    df["ano"] = df.index.year
    g = df.groupby("ano").agg(
        valor=("valor", "sum"),
        inf=("inf", lambda s: s.sum(min_count=len(s))),
        sup=("sup", lambda s: s.sum(min_count=len(s))),
        meses=("valor", lambda s: int(s.notna().sum())),
        meses_estimados=("fonte", lambda s: int((s == "MODIS harmonizado").sum())),
    )
    g = g[g["meses"] == 12].copy()
    g["variacao_pct"] = 100 * g["valor"].pct_change()
    return g.reset_index()


def tendencia(anual: pd.DataFrame, ano_ini: int | None = None, ano_fim: int | None = None) -> dict:
    """Tendência de Theil-Sen com teste de Mann-Kendall (tau de Kendall) sobre totais anuais."""
    a = anual
    if ano_ini:
        a = a[a["ano"] >= ano_ini]
    if ano_fim:
        a = a[a["ano"] <= ano_fim]
    if len(a) < 5:
        return {"n": len(a), "inclinacao": np.nan, "p": np.nan, "pct_ano": np.nan}
    slope, inter, lo, hi = stats.theilslopes(a["valor"], a["ano"])
    tau, p = stats.kendalltau(a["ano"], a["valor"])
    media = a["valor"].mean()
    return {
        "n": len(a),
        "ano_ini": int(a["ano"].min()),
        "ano_fim": int(a["ano"].max()),
        "inclinacao": float(slope),
        "ic_inf": float(lo),
        "ic_sup": float(hi),
        "tau": float(tau),
        "p": float(p),
        "pct_ano": float(100 * slope / media) if media else np.nan,
    }


def texto_tendencia(t: dict) -> str:
    if np.isnan(t.get("inclinacao", np.nan)):
        return "Anos completos insuficientes para estimar tendência (mínimo de 5)."
    direcao = "aumento" if t["inclinacao"] > 0 else "redução"
    sig = "estatisticamente significativa (p < 0,05)" if t["p"] < 0.05 else "sem significância estatística (p ≥ 0,05)"
    def br(v, fmt):
        return format(v, fmt).replace(",", "X").replace(".", ",").replace("X", ".")

    return (
        f"Tendência de {direcao} de {br(abs(t['inclinacao']), ',.0f')} detecções equivalentes por ano "
        f"({br(t['pct_ano'], '+.1f')}% da média ao ano) entre {t['ano_ini']} e {t['ano_fim']}, {sig}; "
        f"Mann-Kendall p = {br(t['p'], '.3f')}."
    )


def sazonalidade(tab: pd.DataFrame, ref_ini: int, ref_fim: int) -> pd.DataFrame:
    ref = tab[(tab["ano"] >= ref_ini) & (tab["ano"] <= ref_fim)]
    g = ref.groupby("mes")["valor"].agg(["mean", "median", lambda s: s.quantile(0.1), lambda s: s.quantile(0.9)])
    g.columns = ["media", "mediana", "p10", "p90"]
    g = g.reindex(range(1, 13))
    g["participacao_pct"] = 100 * g["media"] / g["media"].sum()
    return g.reset_index()


def estacao_do_fogo(saz: pd.DataFrame, fracao: float = 0.8) -> list[int]:
    """Menor conjunto de meses que concentra a fração indicada da atividade média anual."""
    s = saz.sort_values("media", ascending=False)
    acum = s["media"].cumsum() / s["media"].sum()
    n = int((acum < fracao).sum()) + 1
    return sorted(s["mes"].iloc[:n].astype(int).tolist())


def persistencia(tab: pd.DataFrame, limiar: float = 75) -> int:
    """Maior sequência de meses consecutivos acima do percentil indicado."""
    melhor = atual = 0
    anterior = None
    for _, r in tab.sort_values("periodo").iterrows():
        idx = r["ano"] * 12 + r["mes"]
        if anterior is not None and idx != anterior + 1:
            atual = 0
        anterior = idx
        p = r["percentil"]
        atual = atual + 1 if (not np.isnan(p) and p >= limiar) else 0
        melhor = max(melhor, atual)
    return melhor


def meses_criticos_por_ano(tab: pd.DataFrame) -> pd.DataFrame:
    g = tab.assign(critico=tab["classe"] == "Muito acima").groupby("ano")["critico"].sum()
    return g.rename("meses_muito_acima").reset_index()


def nome_mes(m: int, longo: bool = False) -> str:
    return (MESES_LONGOS if longo else MESES)[int(m) - 1]


def fmt(n: float, casas: int = 0) -> str:
    if n is None or (isinstance(n, float) and np.isnan(n)):
        return "—"
    s = f"{n:,.{casas}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")
