import numpy as np
import pandas as pd

from focos import assistente as a
from focos import harmonizacao as h
from focos import indicadores as ind
from tests.test_harmonizacao import serie_sintetica


def contexto():
    s = serie_sintetica(k=6.0, ruido=0.1)
    s.loc["2010-09-01", "modis"] *= 5
    harm, _ = h.serie_harmonizada(s, "mensal")
    tab = ind.tabela_mensal(harm, 2003, 2022)
    anual = ind.totais_anuais(harm)
    valid = h.comparar_metodos(h.pares_sobreposicao(s))
    return a.Contexto("Teste", tab[tab["valor"].notna()], anual, 2003, 2022, valid, "mensal", {"X": anual, "Y": anual.assign(valor=anual["valor"] * np.linspace(1, 2, len(anual)))})


def test_percentil_e_classes():
    assert ind.percentil_empirico(5, np.array([1, 2, 3, 4])) == 100
    assert ind.classe_percentil(95)[0] == "Muito acima"
    assert ind.classe_percentil(50)[0] == "Normal"
    assert ind.classe_percentil(5)[0] == "Muito abaixo"
    assert ind.classe_percentil(np.nan)[0] == "Sem dados"


def test_anomalia_detectada_no_mes_inflado():
    ctx = contexto()
    l = ctx.tab[(ctx.tab["ano"] == 2010) & (ctx.tab["mes"] == 9)].iloc[0]
    assert l["classe"] == "Muito acima"
    assert l["fonte"] == "MODIS harmonizado"


def test_tendencia_detecta_aumento():
    anos = np.arange(2003, 2023)
    t = ind.tendencia(pd.DataFrame({"ano": anos, "valor": 100 + 10 * (anos - 2003)}))
    assert abs(t["inclinacao"] - 10) < 1e-9 and t["p"] < 0.05


def test_estacao_do_fogo():
    saz = pd.DataFrame({"mes": range(1, 13), "media": [0] * 7 + [40, 40, 20, 0, 0]})
    assert ind.estacao_do_fogo(saz) == [8, 9]


def test_assistente_intencoes_e_respostas():
    ctx = contexto()
    casos = {
        "Qual foi o mês com maior atividade de fogo nesta região?": "maior",
        "A atividade atual está acima da média histórica?": "atual",
        "Quais anos apresentaram maiores anomalias?": "anos_anomalos",
        "Como a atividade de fogo mudou nos últimos dez anos?": "tendencia",
        "Qual região apresentou maior aumento relativo?": "aumento_relativo",
        "Qual é a confiabilidade da comparação entre sensores?": "confiabilidade",
        "Qual é a estação do fogo?": "estacao",
        "Qual foi o ano com menor atividade?": "menor",
    }
    for pergunta, intencao in casos.items():
        r = a.responder(pergunta, ctx)
        assert r.intencao == intencao, pergunta
        assert r.texto and r.metodo
    assert "setembro de 2010" in a.responder("Qual foi o mês com maior atividade?", ctx).texto
    assert "Y" in a.responder("Qual região apresentou maior aumento relativo?", ctx).texto
    assert a.responder("bom dia", ctx).intencao == "desconhecida"
