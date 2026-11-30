import numpy as np
import pandas as pd

from focos import harmonizacao as h


def serie_sintetica(k=6.0, ruido=0.0, semente=0):
    rng = np.random.default_rng(semente)
    idx = pd.date_range("2003-01-01", "2024-12-01", freq="MS")
    base = 1000 * (1 + np.sin(2 * np.pi * (idx.month - 3) / 12)) + 50
    modis = rng.poisson(base).astype(float)
    viirs = modis * k * np.exp(rng.normal(0, ruido, len(idx)))
    df = pd.DataFrame({"modis": modis, "viirs": viirs}, index=idx)
    df.loc[df.index < "2012-02-01", "viirs"] = np.nan
    df["modis_valido"] = True
    df["viirs_valido"] = df["viirs"].notna()
    df["modis_frac_alta"] = 0.9
    df["modis_frp_medio"] = 30.0
    return df


def test_fator_global_recupera_razao():
    pares = h.pares_sobreposicao(serie_sintetica(k=6.0))
    assert abs(h.ajustar(pares, "global").params["k"] - 6.0) < 1e-9


def test_harmonizada_nao_soma_sensores_e_usa_viirs_quando_disponivel():
    s = serie_sintetica(k=5.0, ruido=0.1)
    harm, _ = h.serie_harmonizada(s, "mensal")
    pos = harm.index >= "2012-02-01"
    assert (harm.loc[pos, "valor"] == s.loc[pos, "viirs"]).all()
    assert (harm.loc[pos, "fonte"] == "VIIRS observado").all()
    pre = ~pos
    assert (harm.loc[pre, "fonte"] == "MODIS harmonizado").all()
    assert (harm.loc[pre, "inf"] <= harm.loc[pre, "valor"]).all()
    assert (harm.loc[pre, "sup"] >= harm.loc[pre, "valor"]).all()
    assert np.allclose(harm.loc[pre, "valor"] / s.loc[pre, "modis"], 5.0, rtol=0.1)


def test_mes_sem_dados_fica_nan():
    s = serie_sintetica()
    s.loc["2005-06-01", ["modis_valido"]] = False
    harm, _ = h.serie_harmonizada(s, "mensal")
    assert np.isnan(harm.loc["2005-06-01", "valor"])
    assert harm.loc["2005-06-01", "fonte"] == "Sem dados"


def test_validacao_deixa_ano_de_fora_e_harmonizar_reduz_vies():
    pares = h.pares_sobreposicao(serie_sintetica(k=6.0, ruido=0.2))
    comp = h.comparar_metodos(pares).set_index("codigo")
    assert comp.loc["sem", "Viés %"] < -80
    for m in ("global", "mensal", "loglog"):
        assert abs(comp.loc[m, "Viés %"]) < 5
    cv = h.validacao_por_ano(pares, "global")
    assert set(cv["ano"]) == set(pares["ano"])


def test_encolhimento_puxa_fator_mensal_para_global():
    s = serie_sintetica(k=4.0)
    pares = h.pares_sobreposicao(s)
    pares.loc[pares["mes"] == 5, "viirs"] = pares.loc[pares["mes"] == 5, "modis"] * 10
    pares.loc[pares["mes"] == 5, "modis"] = 1.0
    pares.loc[pares["mes"] == 5, "viirs"] = 10.0
    mod = h.ajustar(pares, "mensal")
    assert mod.params["k_mes"][5] < 10
    assert mod.params["k_mes"][5] > mod.params["k"]


def test_bootstrap_contem_fator():
    bs = h.bootstrap_fator_mensal(h.pares_sobreposicao(serie_sintetica(k=6.0, ruido=0.2)), n=60)
    assert ((bs["p05"] <= bs["fator"]) & (bs["fator"] <= bs["p95"])).all()


def test_metricas_basicas():
    m = h.metricas(np.array([10, 20, 30]), np.array([12, 18, 30]))
    assert m["MAE"] == 4 / 3
    assert m["Viés %"] == 0
