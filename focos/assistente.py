"""Assistente de perguntas sobre os dados.

Não usa modelo de linguagem para gerar números: identifica a intenção da pergunta por palavras-chave,
executa um cálculo reproduzível sobre a série harmonizada e devolve a resposta com o método usado.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import indicadores as ind

EXEMPLOS = [
    "Qual foi o mês com maior atividade de fogo nesta região?",
    "A atividade atual está acima da média histórica?",
    "Quais anos apresentaram maiores anomalias?",
    "Como a atividade de fogo mudou nos últimos dez anos?",
    "Qual bioma apresentou maior aumento relativo?",
    "Qual é a confiabilidade da comparação entre sensores?",
    "Qual é a estação do fogo nesta região?",
    "Qual foi o ano com menor atividade?",
]


def normalizar(txt: str) -> str:
    txt = unicodedata.normalize("NFKD", txt.lower())
    return "".join(c for c in txt if not unicodedata.combining(c))


@dataclass
class Resposta:
    texto: str
    metodo: str
    tabela: pd.DataFrame | None = None
    intencao: str = ""
    extras: dict = field(default_factory=dict)


@dataclass
class Contexto:
    regiao: str
    tab: pd.DataFrame  # saída de indicadores.tabela_mensal
    anual: pd.DataFrame  # saída de indicadores.totais_anuais
    ref_ini: int
    ref_fim: int
    validacao: pd.DataFrame | None = None  # saída de harmonizacao.comparar_metodos
    metodo: str = "mensal"
    anuais_por_regiao: dict | None = None  # {nome: DataFrame de totais anuais}


INTENCOES = [
    ("confiabilidade", ["confiab", "incerteza", "sensores", "modis", "viirs", "precis", "erro", "harmoniz"]),
    ("aumento_relativo", ["aumento relativo", "maior aumento", "qual regiao", "qual bioma", "que bioma", "que regiao", "mais aumentou", "cresceu mais"]),
    ("tendencia", ["dez anos", "10 anos", "tendencia", "mudou", "evolu", "ultimos anos", "decada"]),
    ("atual", ["atual", "agora", "ultimo mes", "recente", "acima da media", "abaixo da media", "este mes", "esse mes"]),
    ("anos_anomalos", ["anomal", "atipic", "anos com mais", "piores anos", "anos mais criticos"]),
    ("estacao", ["estacao", "sazonal", "temporada", "periodo critico", "quando", "epoca"]),
    ("menor", ["menor", "minimo", "mais fraco", "menos fogo"]),
    ("maior", ["maior", "pico", "recorde", "maximo", "mais fogo", "pior mes", "mais intens"]),
]


def identificar(pergunta: str) -> str:
    p = normalizar(pergunta)
    for nome, chaves in INTENCOES:
        if any(c in p for c in chaves):
            return nome
    return "desconhecida"


def responder(pergunta: str, ctx: Contexto) -> Resposta:
    intencao = identificar(pergunta)
    fn = {
        "maior": _maior,
        "menor": _menor,
        "atual": _atual,
        "anos_anomalos": _anos_anomalos,
        "tendencia": _tendencia,
        "aumento_relativo": _aumento_relativo,
        "confiabilidade": _confiabilidade,
        "estacao": _estacao,
    }.get(intencao)
    if fn is None:
        return Resposta(
            "Não reconheci a pergunta. Experimente uma das perguntas de exemplo; respondo apenas com cálculos "
            "feitos sobre os dados carregados.",
            "Nenhum cálculo executado.",
            intencao=intencao,
        )
    r = fn(ctx)
    r.intencao = intencao
    return r


def _validos(tab: pd.DataFrame) -> pd.DataFrame:
    return tab[tab["valor"].notna()]


def _rotulo(r) -> str:
    return f"{ind.nome_mes(r['mes'], True)} de {int(r['ano'])}"


def _maior(ctx: Contexto) -> Resposta:
    t = _validos(ctx.tab)
    r = t.loc[t["valor"].idxmax()]
    fonte = "valor observado pelo VIIRS" if r["fonte"] == "VIIRS observado" else (
        f"estimativa harmonizada a partir do MODIS, intervalo de 90%: {ind.fmt(r['inf'])} a {ind.fmt(r['sup'])}"
    )
    top = t.nlargest(5, "valor")[["ano", "mes", "valor", "fonte"]].assign(mes=lambda d: d["mes"].map(ind.nome_mes))
    return Resposta(
        f"Em {ctx.regiao}, o mês com maior atividade foi {_rotulo(r)}, com {ind.fmt(r['valor'])} detecções "
        f"equivalentes VIIRS ({fonte}).",
        "Máximo da série mensal harmonizada (VIIRS observado quando disponível; MODIS harmonizado antes de 2012).",
        top,
    )


def _menor(ctx: Contexto) -> Resposta:
    a = ctx.anual
    if a.empty:
        return Resposta("Não há anos completos na série.", "Totais anuais de anos com 12 meses válidos.")
    r = a.loc[a["valor"].idxmin()]
    return Resposta(
        f"Em {ctx.regiao}, o ano completo com menor atividade foi {int(r['ano'])}, com {ind.fmt(r['valor'])} "
        "detecções equivalentes VIIRS.",
        "Mínimo dos totais anuais (somente anos com os 12 meses disponíveis).",
        a.nsmallest(5, "valor")[["ano", "valor", "meses_estimados"]],
    )


def _atual(ctx: Contexto) -> Resposta:
    t = _validos(ctx.tab)
    r = t.iloc[-1]
    if np.isnan(r["media_ref"]):
        return Resposta("Não há referência histórica para o último mês.", "—")
    sinal = "acima" if r["valor"] > r["media_ref"] else "abaixo"
    alerta = " A mediana histórica deste mês é baixa (< 10 detecções); a anomalia percentual é pouco confiável." if r["baixa_atividade"] else ""
    return Resposta(
        f"O mês mais recente disponível ({_rotulo(r)}) teve {ind.fmt(r['valor'])} detecções em {ctx.regiao}, "
        f"{sinal} da média de {ind.fmt(r['media_ref'])} para {ind.nome_mes(r['mes'], True)} em {ctx.ref_ini}–{ctx.ref_fim} "
        f"({ind.fmt(r['anomalia_pct'], 0)}%). Percentil histórico: {ind.fmt(r['percentil'], 0)} → classe "
        f"\"{r['classe']}\".{alerta} Isto descreve o que já foi observado; não é previsão nem alerta operacional.",
        "Comparação com o mesmo mês do período de referência, excluindo o próprio ano.",
    )


def _anos_anomalos(ctx: Contexto) -> Resposta:
    a = ctx.anual.copy()
    ref = a[(a["ano"] >= ctx.ref_ini) & (a["ano"] <= ctx.ref_fim)]
    if len(ref) < 3:
        return Resposta("Período de referência curto demais.", "—")
    media = ref["valor"].mean()
    a["anomalia_pct"] = 100 * (a["valor"] / media - 1)
    top = a.reindex(a["anomalia_pct"].abs().sort_values(ascending=False).index).head(5)
    partes = [f"{int(r.ano)} ({ind.fmt(r.anomalia_pct, 0)}%)" for r in top.itertuples()]
    return Resposta(
        f"Anos com maiores anomalias em {ctx.regiao}, em relação à média anual de {ctx.ref_ini}–{ctx.ref_fim} "
        f"({ind.fmt(media)} detecções): " + ", ".join(partes) + ".",
        "Anomalia percentual do total anual em relação à média do período de referência.",
        top[["ano", "valor", "anomalia_pct", "meses_estimados"]],
    )


def _tendencia(ctx: Contexto) -> Resposta:
    a = ctx.anual
    if a.empty:
        return Resposta("Sem anos completos.", "—")
    fim = int(a["ano"].max())
    t = ind.tendencia(a, fim - 9, fim)
    return Resposta(
        f"{ctx.regiao}: " + ind.texto_tendencia(t),
        "Inclinação de Theil-Sen e teste de Mann-Kendall sobre os totais anuais dos últimos 10 anos completos.",
        a[a["ano"] >= fim - 9][["ano", "valor", "variacao_pct"]],
    )


def _aumento_relativo(ctx: Contexto) -> Resposta:
    if not ctx.anuais_por_regiao:
        return Resposta("Comparação entre regiões indisponível.", "—")
    linhas = []
    for nome, a in ctx.anuais_por_regiao.items():
        if a.empty:
            continue
        fim = int(a["ano"].max())
        rec = a[a["ano"] > fim - 5]["valor"].mean()
        ant = a[(a["ano"] > fim - 10) & (a["ano"] <= fim - 5)]["valor"].mean()
        if ant and ant > 0:
            linhas.append({"Região": nome, "Média últimos 5 anos": rec, "Média 5 anos anteriores": ant, "Variação %": 100 * (rec / ant - 1)})
    df = pd.DataFrame(linhas).sort_values("Variação %", ascending=False)
    r = df.iloc[0]
    return Resposta(
        f"Maior aumento relativo: {r['Região']} ({ind.fmt(r['Variação %'], 0)}%), comparando a média anual dos "
        "últimos 5 anos completos com a dos 5 anos anteriores.",
        "Razão entre médias anuais de dois blocos de 5 anos, por bioma, na unidade harmonizada.",
        df,
    )


def _confiabilidade(ctx: Contexto) -> Resposta:
    v = ctx.validacao
    if v is None or v.empty:
        return Resposta("Validação indisponível para esta região.", "—")
    sem = v[v["codigo"] == "sem"].iloc[0]
    esc = v[v["codigo"] == ctx.metodo].iloc[0]
    return Resposta(
        f"Na validação deixando um ano inteiro de fora ({int(esc['n'])} meses de sobreposição), o método escolhido "
        f"teve viés de {ind.fmt(esc['Viés %'], 1)}% e erro anual mediano de {ind.fmt(esc['Erro anual mediano %'], 1)}%. "
        f"Sem harmonização (MODIS bruto), o viés seria de {ind.fmt(sem['Viés %'], 1)}%. Isso mostra ajuste estatístico "
        "entre contagens, não equivalência física entre os sensores; antes de 2012 os valores são estimativas com intervalo.",
        "Validação cruzada por blocos anuais no período de sobreposição MODIS × VIIRS S-NPP.",
        v.drop(columns=["codigo"]),
    )


def _estacao(ctx: Contexto) -> Resposta:
    saz = ind.sazonalidade(ctx.tab, ctx.ref_ini, ctx.ref_fim)
    meses = ind.estacao_do_fogo(saz)
    pico = int(saz.loc[saz["media"].idxmax(), "mes"])
    return Resposta(
        f"Em {ctx.regiao}, 80% da atividade média anual ocorre em: "
        + ", ".join(ind.nome_mes(m, True) for m in meses)
        + f". O mês de pico médio é {ind.nome_mes(pico, True)} ({ind.fmt(saz.loc[pico - 1, 'participacao_pct'], 0)}% do ano).",
        f"Climatologia mensal média de {ctx.ref_ini}–{ctx.ref_fim}.",
        saz.assign(mes=saz["mes"].map(ind.nome_mes)),
    )
