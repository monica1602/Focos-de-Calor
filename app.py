"""FireSync: Calendário Inteligente de Queimadas (MODIS + VIIRS harmonizados)."""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from focos import assistente as ast_
from focos import dados, harmonizacao as h, indicadores as ind, relatorio

st.set_page_config(page_title="FireSync · Focos de Calor harmonizados", page_icon="🔥", layout="wide")

PAGINAS = ["Início", "Calendário", "Mapa", "Harmonização", "Análises", "Assistente", "Relatórios", "Aprenda"]
TIPOS = ["Brasil", "Bioma", "UF", "Área personalizada"]
METODOS_USO = {k: v for k, v in h.METODOS.items() if k != "sem"}
ANO_MIN_REF, ANO_MAX_REF = 2003, 2025
COR_FONTE = {"VIIRS observado": "#B91C1C", "MODIS harmonizado": "#F59E0B", "Sem dados": "#9CA3AF"}
UNIDADE = "detecções equivalentes VIIRS"


# ---------------------------------------------------------------- estado e link compartilhável
def _init_estado():
    qp = st.query_params
    padrao = {
        "page": "Início", "tipo": "Brasil", "regiao": "Brasil", "modis": list(dados.MODIS_OPCOES)[0],
        "metodo": "mensal", "ref_ini": 2003, "ref_fim": 2022, "conf": False, "lat": -9.0, "lon": -55.0, "raio": 150,
    }
    for k, v in padrao.items():
        if k in st.session_state:
            continue
        if k in qp:
            try:
                bruto = qp[k]
                v = type(v)(bruto) if not isinstance(v, bool) else bruto == "1"
            except (TypeError, ValueError):
                pass
        st.session_state[k] = v
    if st.session_state["page"] not in PAGINAS:
        st.session_state["page"] = "Início"
    if "historico" not in st.session_state:
        st.session_state["historico"] = []


def _link_compartilhavel() -> str:
    ss = st.session_state
    chaves = ["page", "tipo", "regiao", "modis", "metodo", "ref_ini", "ref_fim", "conf"]
    if ss["tipo"] == "Área personalizada":
        chaves += ["lat", "lon", "raio"]
    from urllib.parse import urlencode

    return "?" + urlencode({k: (int(ss[k]) if isinstance(ss[k], bool) else ss[k]) for k in chaves})


# ---------------------------------------------------------------- cálculos (com cache)
@st.cache_data(show_spinner="Harmonizando a série…")
def calcular(tipo, regiao, lat, lon, raio, modis_key, metodo, ref_ini, ref_fim, conf):
    sats = dados.MODIS_OPCOES[modis_key]
    if tipo == "Área personalizada":
        serie = dados.serie_area(lat, lon, raio, sats, conf)
        area = dados.area_celulas_circulo(lat, lon, raio)
        nome = f"Área ({lat:.2f}, {lon:.2f}, raio {raio} km)"
    else:
        serie = dados.serie_regiao(tipo, regiao, sats, conf)
        area = dados.area_km2(tipo, regiao)
        nome = dados.nome_regiao(tipo, regiao)
    harm, info = h.serie_harmonizada(serie, metodo)
    pares = h.pares_sobreposicao(serie)
    valid = h.comparar_metodos(pares) if len(pares) >= 12 else pd.DataFrame()
    tab = ind.tabela_mensal(harm, ref_ini, ref_fim, area)
    anual = ind.totais_anuais(harm)
    info = {k: v for k, v in info.items() if k != "modelo"}
    return {"nome": nome, "serie": serie, "harm": harm, "info": info, "pares": pares, "valid": valid,
            "tab": tab, "anual": anual, "area": area}


@st.cache_data(show_spinner=False)
def anuais_biomas(modis_key, metodo, conf):
    sats = dados.MODIS_OPCOES[modis_key]
    out = {}
    for b in dados.BIOMAS:
        harm, _ = h.serie_harmonizada(dados.serie_regiao("Bioma", b, sats, conf), metodo)
        out[b] = ind.totais_anuais(harm)
    return out


@st.cache_data(show_spinner=False)
def bootstrap(pares_json: str):
    pares = pd.read_json(io.StringIO(pares_json), orient="split")
    return h.bootstrap_fator_mensal(pares)


@st.cache_data(show_spinner=False)
def sensibilidade_tabela():
    return h.sensibilidade_grade(dados.sensibilidade())


@st.cache_data(show_spinner=False)
def grade_filtrada(sat, ano_ini, ano_fim, meses, conf):
    g = dados.grade()
    g = g[(g["satelite"] == sat) & g["ano"].between(ano_ini, ano_fim) & g["mes"].isin(meses)]
    col = "n_alta_conf" if conf else "n_focos"
    c = g.groupby(["lat", "lon"]).agg(n=(col, "sum"), frp=("frp_soma", "sum"), tot=("n_focos", "sum"), alta=("n_alta_conf", "sum")).reset_index()
    c = c[c["n"] > 0]
    c["frp_medio"] = c["frp"] / c["tot"]
    c["pct_alta"] = 100 * c["alta"] / c["tot"]
    return c


# ---------------------------------------------------------------- componentes visuais
def fig_serie(r, mostrar_brutos=True):
    harm = r["harm"]
    fig = go.Figure()
    est = harm[harm["fonte"] == "MODIS harmonizado"]
    bx, by = [], []
    blocos = (harm["fonte"] != "MODIS harmonizado").cumsum()[harm["fonte"] == "MODIS harmonizado"]
    for _, g in est.groupby(blocos):
        bx += list(g.index) + list(g.index[::-1]) + [None]
        by += list(g["sup"]) + list(g["inf"][::-1]) + [None]
    fig.add_trace(go.Scatter(x=bx, y=by,
                             fill="toself", fillcolor="rgba(245,158,11,0.25)", line=dict(width=0), hoverinfo="skip",
                             name="Intervalo de 90% (estimativa)"))
    fig.add_trace(go.Scatter(x=harm.index, y=harm["valor"], mode="lines", line=dict(color="#7C2D12", width=2),
                             name=f"Série harmonizada ({UNIDADE})",
                             customdata=harm[["fonte"]], hovertemplate="%{x|%m/%Y}: %{y:,.0f}<br>%{customdata[0]}<extra></extra>"))
    if mostrar_brutos:
        fig.add_trace(go.Scatter(x=harm.index, y=harm["modis"], mode="lines", line=dict(color="#2563EB", width=1, dash="dot"),
                                 name="MODIS bruto"))
        fig.add_trace(go.Scatter(x=harm.index, y=harm["viirs"], mode="lines", line=dict(color="#DC2626", width=1, dash="dash"),
                                 name="VIIRS S-NPP bruto"))
    fig.add_vline(x=pd.Timestamp("2012-02-01"), line_dash="dot", line_color="#6B7280")
    fig.add_annotation(x=pd.Timestamp("2012-02-01"), y=1, yref="paper", text="início do VIIRS S-NPP", showarrow=False, xanchor="left")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.2),
                      yaxis_title="Detecções por mês", hovermode="x unified")
    return fig


def tabela_ano_mes(tab, coluna):
    m = tab.pivot(index="ano", columns="mes", values=coluna).reindex(columns=range(1, 13))
    m.columns = ind.MESES
    return m


def fig_calendario_mensal(tab, log=True):
    v = tabela_ano_mes(tab, "valor")
    simb = tabela_ano_mes(tab, "simbolo")
    fonte = tabela_ano_mes(tab, "fonte")
    texto = simb.where(fonte != "MODIS harmonizado", simb + "*").fillna("○")
    z = np.log10(v + 1) if log else v
    ticks = [0, 1, 2, 3, 4, 5, 6]
    fig = go.Figure(go.Heatmap(
        z=z.values, x=v.columns, y=v.index, text=texto.values, texttemplate="%{text}", textfont=dict(size=10),
        colorscale="YlOrRd", customdata=np.dstack([v.values, fonte.values]),
        hovertemplate="%{x}/%{y}<br>%{customdata[0]:,.0f} detecções<br>%{customdata[1]}<extra></extra>",
        colorbar=dict(title="Detecções", tickvals=ticks if log else None, ticktext=[f"{10**t - 1:,.0f}" for t in ticks] if log else None),
        xgap=1, ygap=1,
    ))
    fig.update_layout(height=max(380, 22 * len(v)), yaxis=dict(autorange="reversed", dtick=1), margin=dict(l=10, r=10, t=10, b=10),
                      plot_bgcolor="#E5E7EB")
    return fig


def fig_matriz_anomalias(tab):
    p = tabela_ano_mes(tab, "percentil")
    simb = tabela_ano_mes(tab, "simbolo")
    inc = tabela_ano_mes(tab, "classe_incerta").eq(True)
    baixa = tabela_ano_mes(tab, "baixa_atividade").eq(True)
    texto = simb.where(~inc, simb + "?").where(~baixa, simb + "ˡ").fillna("○")
    pct = tabela_ano_mes(tab, "anomalia_pct")
    fig = go.Figure(go.Heatmap(
        z=p.values - 50, x=p.columns, y=p.index, text=texto.values, texttemplate="%{text}", zmid=0, zmin=-50, zmax=50,
        colorscale="RdBu_r", customdata=np.dstack([p.values, pct.values]), xgap=1, ygap=1,
        hovertemplate="%{x}/%{y}<br>Percentil %{customdata[0]:.0f}<br>Anomalia %{customdata[1]:+.0f}%<extra></extra>",
        colorbar=dict(title="Percentil", tickvals=[-50, -25, 0, 25, 50], ticktext=["0", "25", "50", "75", "100"]),
    ))
    fig.update_layout(height=max(380, 22 * len(p)), yaxis=dict(autorange="reversed", dtick=1), margin=dict(l=10, r=10, t=10, b=10),
                      plot_bgcolor="#E5E7EB")
    return fig


def fig_calendario_diario(tipo, regiao, ano, sat):
    d = dados.diario()
    d = d[(d["regiao_tipo"] == tipo) & (d["regiao"] == regiao) & (d["satelite"] == sat) & (d["data"].dt.year == ano)]
    obs = dados._ler("dias_observados.parquet")
    obs["data"] = pd.to_datetime(obs["data"])
    obs = set(obs[(obs["satelite"] == sat) & (obs["data"].dt.year == ano)]["data"])
    dias = pd.date_range(f"{ano}-01-01", f"{ano}-12-31")
    cont = d.set_index("data")["n_focos"].reindex(dias)
    cont = cont.where(~cont.index.isin(obs) | cont.notna(), np.nan)
    cont[cont.index.isin(obs) & cont.isna()] = 0
    sem = ~cont.index.isin(obs)
    df = pd.DataFrame({"data": dias, "n": cont.values, "sem": sem})
    inicio = dias[0] - pd.Timedelta(days=dias[0].weekday())
    df["semana"] = ((df["data"] - inicio).dt.days // 7).astype(int)
    df["dia"] = df["data"].dt.weekday
    z = df.pivot(index="dia", columns="semana", values="n")
    datas = df.pivot(index="dia", columns="semana", values="data")
    txt = df.assign(t=np.where(df["sem"], "s/d", "")).pivot(index="dia", columns="semana", values="t")
    fig = go.Figure(go.Heatmap(
        z=np.log10(z.values.astype(float) + 1), x=z.columns, y=["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"],
        colorscale="YlOrRd", text=txt.values, texttemplate="%{text}", textfont=dict(size=7), xgap=2, ygap=2,
        customdata=np.dstack([z.values, datas.astype(str).values]),
        hovertemplate="%{customdata[1]}<br>%{customdata[0]:,.0f} detecções<extra></extra>",
        colorbar=dict(title="Detecções", tickvals=[0, 1, 2, 3, 4], ticktext=["0", "9", "99", "999", "9.999"]),
    ))
    meses = pd.date_range(f"{ano}-01-01", periods=12, freq="MS")
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#D1D5DB",
                      xaxis=dict(tickvals=[((m - inicio).days // 7) for m in meses], ticktext=ind.MESES),
                      yaxis=dict(autorange="reversed"))
    return fig, int(sem.sum())


def legenda_classes():
    st.caption(
        "Símbolos (não dependem só da cor): ▲▲ muito acima (≥ P90) · ▲ acima (P75–P90) · ● normal · ▼ abaixo (P10–P25) · "
        "▼▼ muito abaixo (≤ P10) · ○ sem dados · * estimado a partir do MODIS · ? classe incerta pelo intervalo de 90% · "
        "ˡ baixa atividade histórica (anomalia percentual pouco confiável)."
    )


def baixar_csv(df: pd.DataFrame, nome: str, rotulo: str):
    st.download_button(rotulo, df.to_csv(index=False).encode("utf-8"), file_name=nome, mime="text/csv")


# ---------------------------------------------------------------- barra lateral
_init_estado()
ss = st.session_state
with st.sidebar:
    st.markdown("## 🔥 FireSync")
    st.caption("Calendário Inteligente de Queimadas · MODIS + VIIRS harmonizados")
    st.radio("Navegação", PAGINAS, key="page")
    st.divider()
    st.selectbox("Recorte", TIPOS, key="tipo")
    if ss["tipo"] == "Brasil":
        ss["regiao"] = "Brasil"
    elif ss["tipo"] == "Bioma":
        if ss["regiao"] not in dados.BIOMAS:
            ss["regiao"] = "Amazônia"
        st.selectbox("Bioma", dados.BIOMAS, key="regiao")
    elif ss["tipo"] == "UF":
        r = dados.regioes()
        ufs = r[r["regiao_tipo"] == "UF"].sort_values("regiao")
        if ss["regiao"] not in set(ufs["regiao"]):
            ss["regiao"] = "MT"
        st.selectbox("Estado", ufs["regiao"].tolist(), key="regiao",
                     format_func=lambda u: f"{u} · {ufs.set_index('regiao').loc[u, 'uf_nome']}")
    else:
        c1, c2 = st.columns(2)
        c1.number_input("Latitude", -34.0, 6.0, key="lat", step=0.25, format="%.2f")
        c2.number_input("Longitude", -74.0, -34.0, key="lon", step=0.25, format="%.2f")
        st.slider("Raio (km)", 30, 500, key="raio", step=10)
        st.caption("A área é aproximada pelas células de 0,25° cujo centro está dentro do raio.")
    st.selectbox("MODIS de referência", list(dados.MODIS_OPCOES), key="modis",
                 help="Aqua passa às 13h30, como o VIIRS S-NPP: é o par mais comparável. Terra + Aqua exige os dois satélites operando.")
    st.selectbox("Método de harmonização", list(METODOS_USO), key="metodo", format_func=METODOS_USO.get)
    st.slider("Período de referência (anomalias)", ANO_MIN_REF, ANO_MAX_REF, (ss["ref_ini"], ss["ref_fim"]), key="_ref")
    ss["ref_ini"], ss["ref_fim"] = ss["_ref"]
    st.checkbox("Só detecções de confiança nominal/alta", key="conf",
                help="MODIS: confiança ≥ 30. VIIRS: classes 'nominal' e 'alta'.")
    st.divider()
    st.caption("Link desta análise (copie e cole após o endereço do site):")
    st.code(_link_compartilhavel(), language=None)

R = calcular(ss["tipo"], ss["regiao"], float(ss["lat"]), float(ss["lon"]), int(ss["raio"]), ss["modis"], ss["metodo"],
             int(ss["ref_ini"]), int(ss["ref_fim"]), bool(ss["conf"]))
tab, anual, valid = R["tab"], R["anual"], R["valid"]
validos = tab[tab["valor"].notna()]
pagina = ss["page"]

if validos.empty or valid.empty:
    st.title(R["nome"])
    st.warning("Há poucas detecções neste recorte para harmonizar os sensores. Aumente o raio ou escolha outra região.")
    st.stop()


# ---------------------------------------------------------------- páginas
def pagina_inicio():
    st.title(f"Atividade de fogo · {R['nome']}")
    st.markdown(
        f"Série contínua de **{validos['periodo'].min():%m/%Y} a {validos['periodo'].max():%m/%Y}** em **{UNIDADE}**: "
        "VIIRS S-NPP observado desde 2012 e MODIS harmonizado (com intervalo de incerteza) antes disso."
    )
    if validos["valor"].sum() == 0:
        brutos = R["serie"][["modis", "viirs"]].fillna(0).sum()
        if brutos.sum() == 0:
            st.info("Nenhum foco de calor foi detectado neste recorte em todo o período: não há recorde, tendência nem estação do fogo para calcular.")
        else:
            st.warning(f"A série harmonizada é zero em todo o período, embora o MODIS tenha registrado {ind.fmt(brutos['modis'])} detecções "
                       "brutas: o VIIRS não detectou focos nos meses de sobreposição, então o fator de conversão estimado é zero. "
                       "Não há recorde, tendência nem estação do fogo para calcular; escolha uma área maior.")
        return
    ult_ano = anual.iloc[-1] if len(anual) else None
    pico = validos.loc[validos["valor"].idxmax()]
    ult = validos.iloc[-1]
    c = st.columns(4)
    if ult_ano is not None:
        c[0].metric(f"Total em {int(ult_ano['ano'])}", ind.fmt(ult_ano["valor"]),
                    f"{ind.fmt(ult_ano['variacao_pct'], 0)}% vs ano anterior" if not np.isnan(ult_ano["variacao_pct"]) else None,
                    delta_color="inverse")
    c[1].metric("Mês recorde", f"{ind.nome_mes(pico['mes'])}/{int(pico['ano'])}", ind.fmt(pico["valor"]), delta_color="off")
    c[2].metric(f"Último mês ({ind.nome_mes(ult['mes'])}/{int(ult['ano'])})", f"{ult['simbolo']} {ult['classe']}",
                f"percentil {ind.fmt(ult['percentil'])}", delta_color="off")
    if R["area"]:
        dens = anual.tail(5)["valor"].mean() / R["area"] * 1000 if len(anual) else np.nan
        c[3].metric("Densidade (média 5 anos)", f"{ind.fmt(dens, 1)}", "detecções/1.000 km²/ano", delta_color="off")
    st.plotly_chart(fig_serie(R), width="stretch")
    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("Totais anuais")
        fig = go.Figure(go.Bar(x=anual["ano"], y=anual["valor"], marker_color=np.where(anual["meses_estimados"] > 0, "#F59E0B", "#B91C1C"),
                               error_y=dict(type="data", symmetric=False, array=anual["sup"] - anual["valor"], arrayminus=anual["valor"] - anual["inf"]),
                               hovertemplate="%{x}: %{y:,.0f}<extra></extra>"))
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title=UNIDADE)
        st.plotly_chart(fig, width="stretch")
        st.caption("Laranja: anos com meses estimados a partir do MODIS (barra de erro = intervalo de 90%). Vermelho: VIIRS observado.")
    with col2:
        st.subheader("Resumo")
        st.markdown(f"- {ind.texto_tendencia(ind.tendencia(anual))}")
        saz = ind.sazonalidade(tab, ss["ref_ini"], ss["ref_fim"])
        est = ind.estacao_do_fogo(saz)
        st.markdown(f"- Estação do fogo (80% da atividade): **{', '.join(ind.nome_mes(m) for m in est)}**.")
        crit = ind.meses_criticos_por_ano(validos)
        st.markdown(f"- Meses ▲▲ muito acima do padrão histórico: **{int(crit['meses_muito_acima'].sum())}**; "
                    f"maior sequência de meses acima do P75: **{ind.persistencia(validos)}**.")
        esc = valid[valid["codigo"] == ss["metodo"]].iloc[0]
        st.markdown(f"- Validação da harmonização: viés de **{ind.fmt(esc['Viés %'], 1)}%** e erro anual mediano de "
                    f"**{ind.fmt(esc['Erro anual mediano %'], 1)}%** (anos deixados de fora).")
        st.info("Focos de calor indicam pixels com fogo ativo na passagem do satélite. Não são número de incêndios nem área queimada.")


def pagina_calendario():
    st.title(f"Calendário de fogo · {R['nome']}")
    abas = st.tabs(["Calendário mensal", "Matriz de anomalias", "Calendário diário", "Comparar períodos"])
    with abas[0]:
        st.caption("Anos nas linhas, meses nas colunas. Cor em escala logarítmica para que meses fracos e fortes fiquem legíveis. "
                   "Indicado para gestores: mostra quando o fogo se concentra e quais meses fogem do padrão.")
        st.plotly_chart(fig_calendario_mensal(tab), width="stretch")
        legenda_classes()
    with abas[1]:
        st.caption(f"Percentil de cada mês em relação ao mesmo mês em {ss['ref_ini']}–{ss['ref_fim']} (o próprio ano é excluído). "
                   "Azul = abaixo do padrão, vermelho = acima. Indicado para pesquisadores.")
        st.plotly_chart(fig_matriz_anomalias(tab), width="stretch")
        legenda_classes()
    with abas[2]:
        if ss["tipo"] == "Área personalizada":
            st.info("O calendário diário está disponível para Brasil, biomas e estados.")
        else:
            c1, c2 = st.columns(2)
            ano = c1.selectbox("Ano", list(range(2025, 2000, -1)), key="cal_ano")
            sat = c2.selectbox("Sensor (contagem bruta, todas as confianças, sem harmonização)", ["S-NPP", "Aqua", "Terra"], key="cal_sat")
            fig, nsem = fig_calendario_diario(ss["tipo"], ss["regiao"], ano, sat)
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Dias cinza com 's/d': o satélite não registrou nenhum foco no Brasil (falha ou ausência de dados) — {nsem} dias neste ano. "
                       "Dias claros sem 's/d' são zero observado. Contagens diárias não são harmonizadas nem filtradas por confiança.")
    with abas[3]:
        anos = sorted(validos["ano"].unique())
        c1, c2 = st.columns(2)
        a = c1.select_slider("Período A", anos, value=(anos[0], min(anos[0] + 9, anos[-1])), key="cmp_a")
        b = c2.select_slider("Período B", anos, value=(max(anos[-1] - 9, anos[0]), anos[-1]), key="cmp_b")
        def media(rng):
            return validos[validos["ano"].between(*rng)].groupby("mes")["valor"].mean().reindex(range(1, 13))
        ma, mb = media(a), media(b)
        fig = go.Figure([go.Bar(x=ind.MESES, y=ma, name=f"{a[0]}–{a[1]}", marker_color="#93C5FD"),
                         go.Bar(x=ind.MESES, y=mb, name=f"{b[0]}–{b[1]}", marker_color="#B91C1C")])
        fig.update_layout(barmode="group", height=340, yaxis_title=f"Média mensal ({UNIDADE})", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        dif = pd.DataFrame({"Mês": ind.MESES, f"Média {a[0]}–{a[1]}": ma.values, f"Média {b[0]}–{b[1]}": mb.values,
                            "Variação %": 100 * (mb.values / ma.values - 1)})
        st.dataframe(dif.round(1), hide_index=True, width="stretch")
    st.subheader("Detalhe de um mês")
    c1, c2 = st.columns(2)
    anos_v = sorted(validos["ano"].unique(), reverse=True)
    ano_d = c1.selectbox("Ano", anos_v, key="det_ano")
    mes_d = c2.selectbox("Mês", list(range(1, 13)), format_func=lambda m: ind.nome_mes(m, True), key="det_mes",
                         index=int(validos[validos["ano"] == ano_d]["mes"].max()) - 1)
    linha = tab[(tab["ano"] == ano_d) & (tab["mes"] == mes_d)]
    if linha.empty or np.isnan(linha.iloc[0]["valor"]):
        st.write("Sem dados para este mês.")
    else:
        l = linha.iloc[0]
        c = st.columns(4)
        c[0].metric("Detecções", ind.fmt(l["valor"]), l["fonte"], delta_color="off")
        c[1].metric("Média histórica do mês", ind.fmt(l["media_ref"]), f"{ind.fmt(l['anomalia_pct'], 0)}%", delta_color="inverse")
        c[2].metric("Percentil", ind.fmt(l["percentil"]), f"{l['simbolo']} {l['classe']}", delta_color="off")
        c[3].metric("Intervalo de 90%", f"{ind.fmt(l['inf'])} – {ind.fmt(l['sup'])}")
        if l["classe_incerta"]:
            st.warning("A classe deste mês muda dentro do intervalo de incerteza da harmonização: interprete com cautela.")
        if l["baixa_atividade"]:
            st.warning("Mês com pouca atividade histórica: pequenas diferenças geram grandes anomalias percentuais.")
    baixar_csv(tab, f"firesync_calendario_{ss['regiao']}.csv", "Baixar tabela do calendário (CSV)")


def pagina_mapa():
    st.title("Mapa de focos de calor")
    c = st.columns(4)
    sat = c[0].selectbox("Sensor", ["S-NPP", "Aqua", "Terra"], format_func={"S-NPP": "VIIRS S-NPP (375 m)", "Aqua": "MODIS Aqua (1 km)", "Terra": "MODIS Terra (1 km)"}.get, key="mapa_sat")
    ano_min = 2012 if sat == "S-NPP" else (2003 if sat == "Aqua" else 2001)
    anos = c[1].slider("Anos", ano_min, 2025, (max(ano_min, 2024), 2024), key=f"mapa_anos_{sat}")
    meses = c[2].multiselect("Meses", list(range(1, 13)), default=list(range(1, 13)), format_func=ind.nome_mes, key="mapa_meses")
    modo = c[3].radio("Visualização", ["Período", "Diferença entre períodos"], key="mapa_modo")
    if not meses:
        st.warning("Escolha ao menos um mês.")
        return
    biomas_geo = dados.geojson("biomas.geojson")
    camadas = [dict(source=biomas_geo, type="line", color="#374151", line=dict(width=1))]
    if ss["tipo"] == "Área personalizada":
        ang = np.linspace(0, 2 * np.pi, 72)
        lat_c = ss["lat"] + (ss["raio"] / 111.0) * np.sin(ang)
        lon_c = ss["lon"] + (ss["raio"] / (111.0 * np.cos(np.radians(ss["lat"])))) * np.cos(ang)
        circ = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[float(x), float(y)] for x, y in zip(lon_c, lat_c)]}}
        camadas.append(dict(source=circ, type="line", color="#1D4ED8", line=dict(width=3)))
    if modo == "Período":
        cel = grade_filtrada(sat, anos[0], anos[1], tuple(meses), bool(ss["conf"]))
        cel = cel.assign(log=np.log10(cel["n"]))
        fig = px.scatter_map(cel, lat="lat", lon="lon", color="log", color_continuous_scale="YlOrRd", zoom=3.2, height=620,
                             center=dict(lat=-14, lon=-53), opacity=0.8, custom_data=["n", "frp_medio", "pct_alta"])
        fig.update_traces(marker=dict(size=6), hovertemplate="Célula %{lat:.2f}, %{lon:.2f}<br>%{customdata[0]:,} detecções"
                                                             "<br>FRP médio (todas as detecções) %{customdata[1]:.1f} MW<br>%{customdata[2]:.0f}% confiança nominal/alta<extra></extra>")
        fig.update_coloraxes(colorbar=dict(title="Detecções", tickvals=[0, 1, 2, 3, 4], ticktext=["1", "10", "100", "1.000", "10.000"]))
    else:
        c1, c2 = st.columns(2)
        b = c1.slider("Período de comparação", ano_min, 2025, (max(ano_min, 2019), max(ano_min, 2019)), key=f"mapa_b_{sat}")
        c2.caption("Mesmo sensor nos dois períodos: a diferença não mistura MODIS e VIIRS. Valores são médias anuais por célula.")
        ca = grade_filtrada(sat, anos[0], anos[1], tuple(meses), bool(ss["conf"])).set_index(["lat", "lon"])["n"] / (anos[1] - anos[0] + 1)
        cb = grade_filtrada(sat, b[0], b[1], tuple(meses), bool(ss["conf"])).set_index(["lat", "lon"])["n"] / (b[1] - b[0] + 1)
        cel = pd.concat([ca.rename("a"), cb.rename("b")], axis=1).fillna(0).reset_index()
        cel["dif"] = cel["a"] - cel["b"]
        lim = float(np.nanpercentile(np.abs(cel["dif"]), 98)) or 1
        fig = px.scatter_map(cel, lat="lat", lon="lon", color="dif", color_continuous_scale="RdBu_r", range_color=(-lim, lim), zoom=3.2,
                             height=620, center=dict(lat=-14, lon=-53), opacity=0.85, custom_data=["a", "b"])
        fig.update_traces(marker=dict(size=6), hovertemplate=f"{anos[0]}–{anos[1]}: %{{customdata[0]:,.0f}}/ano<br>{b[0]}–{b[1]}: %{{customdata[1]:,.0f}}/ano<extra></extra>")
        fig.update_coloraxes(colorbar=dict(title=f"{anos[0]}–{anos[1]}<br>menos<br>{b[0]}–{b[1]}"))
    fig.update_layout(map_style="carto-positron", map_layers=camadas, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width="stretch")
    st.caption("Cada ponto é uma célula de 0,25° (≈ 28 km). Contorno cinza: biomas (IBGE). Para analisar uma área, escolha "
               "'Área personalizada' na barra lateral e informe coordenadas e raio (círculo azul).")
    if modo == "Período":
        st.subheader("Concentrações espaciais: 10 células com mais detecções")
        top = cel.nlargest(10, "n")[["lat", "lon", "n", "frp_medio", "pct_alta"]]
        st.dataframe(top.rename(columns={"n": "Detecções", "frp_medio": "FRP médio, todas as detecções (MW)", "pct_alta": "% conf. nominal/alta"}).round(1),
                     hide_index=True, width="stretch")
        gj = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"deteccoes": int(r.n), "frp_medio_mw": round(float(r.frp_medio), 2), "sensor": sat,
                                               "anos": f"{anos[0]}-{anos[1]}"},
             "geometry": {"type": "Polygon", "coordinates": [[[r.lon - .125, r.lat - .125], [r.lon + .125, r.lat - .125],
                                                               [r.lon + .125, r.lat + .125], [r.lon - .125, r.lat + .125], [r.lon - .125, r.lat - .125]]]}}
            for r in cel.itertuples()]}
        c1, c2 = st.columns(2)
        c1.download_button("Baixar células (GeoJSON)", json.dumps(gj).encode(), file_name=f"firesync_grade_{sat}_{anos[0]}_{anos[1]}.geojson",
                           mime="application/geo+json")
        with c2:
            baixar_csv(cel, f"firesync_grade_{sat}_{anos[0]}_{anos[1]}.csv", "Baixar células (CSV)")


def pagina_harmonizacao():
    st.title(f"Harmonização MODIS × VIIRS · {R['nome']}")
    pares = R["pares"]
    st.markdown(
        "O VIIRS (375 m) detecta muito mais focos que o MODIS (1 km), porque enxerga fogos menores. Simplesmente **juntar** "
        "MODIS até 2011 e VIIRS depois cria um salto artificial em 2012. A harmonização usa os anos em que os dois sensores "
        "operam juntos para estimar quantas detecções o VIIRS teria registrado antes de existir."
    )
    serie = R["serie"]
    ing = serie["viirs"].where(serie["viirs_valido"], serie["modis"])
    fig = go.Figure([go.Scatter(x=ing.index, y=ing.rolling(12, min_periods=12).sum(), name="Concatenação ingênua (MODIS → VIIRS)", line=dict(color="#6B7280", dash="dot")),
                     go.Scatter(x=R["harm"].index, y=R["harm"]["valor"].rolling(12, min_periods=12).sum(), name="Série harmonizada", line=dict(color="#B91C1C", width=2))])
    fig.update_layout(height=300, yaxis_title="Soma móvel de 12 meses", margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")
    if len(pares) == 0 or pares["modis"].sum() == 0:
        st.info("O MODIS não registrou nenhum foco nos meses de sobreposição deste recorte, então não há relação entre os sensores "
                "para calibrar nem validar. Escolha uma área maior ou com atividade de fogo.")
        return

    st.subheader("1. Comparação dos métodos (validação sem vazamento temporal)")
    v = valid.drop(columns=["codigo"]).copy()
    st.dataframe(v.round({"MAE": 0, "RMSE": 0, "Viés": 0, "Viés %": 1, "r (log)": 3, "Erro anual mediano %": 1,
                          "Viés % (treino ≤2018, teste >2018)": 1}), hide_index=True, width="stretch")
    st.caption(f"{len(pares)} meses de sobreposição com cobertura ≥ 80% dos dois sensores. Cada ano é previsto por um modelo treinado "
               "sem aquele ano (validação cruzada por blocos anuais); a última coluna treina até 2018 e testa de 2019 em diante. "
               "Métricas em detecções mensais. O método recomendado não é necessariamente o de menor erro: ele é simples, explicável e estável.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Relação mensal MODIS × VIIRS (sobreposição)**")
        fig = px.scatter(pares.reset_index(), x="modis", y="viirs", color="ano", log_x=True, log_y=True, height=360,
                         labels={"modis": "MODIS (detecções/mês)", "viirs": "VIIRS S-NPP (detecções/mês)", "ano": "Ano"},
                         color_continuous_scale="Viridis")
        k = valid[valid["codigo"] == "global"]
        mx = np.logspace(0, np.log10(max(pares["modis"].max(), 10)), 30)
        kg = pares["viirs"].sum() / pares["modis"].sum()
        fig.add_trace(go.Scatter(x=mx, y=mx * kg, mode="lines", name=f"fator global {kg:.2f}", line=dict(color="black", dash="dash")))
        fig.add_trace(go.Scatter(x=mx, y=mx, mode="lines", name="1:1", line=dict(color="#9CA3AF")))
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**Fator por mês do ano (VIIRS/MODIS) e intervalo de 90% (bootstrap por anos)**")
        bs = bootstrap(pares[["modis", "viirs", "mes", "ano"]].to_json(orient="split", date_format="iso"))
        fig = go.Figure([go.Scatter(x=ind.MESES, y=bs["p95"], line=dict(width=0), showlegend=False, hoverinfo="skip"),
                         go.Scatter(x=ind.MESES, y=bs["p05"], fill="tonexty", fillcolor="rgba(185,28,28,0.2)", line=dict(width=0), name="IC 90%"),
                         go.Scatter(x=ind.MESES, y=bs["fator"], mode="lines+markers", line=dict(color="#B91C1C"), name="fator")])
        fig.update_layout(height=360, yaxis_title="VIIRS / MODIS", margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig, width="stretch")
    st.subheader("2. Estabilidade temporal do fator")
    fa = h.fator_por_ano(pares)
    t = h.tendencia_fator(fa)
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = px.line(fa, x="ano", y="razao", markers=True, height=300, labels={"razao": "VIIRS / MODIS no ano", "ano": "Ano"})
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        if not np.isnan(t["inclinacao"]):
            sig = "significativa" if t["p"] < 0.05 else "não significativa"
            st.markdown(f"Inclinação de Theil-Sen: **{t['inclinacao']:+.3f} por ano** (IC 95%: {t['ic_inf']:+.3f} a {t['ic_sup']:+.3f}); "
                        f"Mann-Kendall p = {t['p']:.2f} ({sig}).")
        st.caption("Um fator que muda com o tempo indica deriva de órbita (Terra e Aqua estão saindo dos horários originais desde 2020–2022), "
                   "mudança de algoritmo ou de regime de fogo. Nesse caso, um único fator para todo o período pode introduzir viés.")
    st.subheader("3. Correção excessiva e incerteza")
    cv = h.validacao_por_ano(pares, ss["metodo"])
    c1, c2 = st.columns(2)
    with c1:
        va = h.vies_por_atividade(cv)
        if not va.empty:
            st.markdown("**Viés por faixa de atividade (validação)**")
            st.dataframe(va.rename(columns={"faixa": "Atividade observada", "obs": "Observado", "prev": "Previsto", "n": "Meses"}).round(1),
                         hide_index=True, width="stretch")
            st.caption("Viés grande nos meses de baixa atividade indica correção excessiva onde há poucos focos.")
    with c2:
        st.markdown("**Observado × previsto (anos deixados de fora)**")
        fig = px.scatter(cv, x="viirs", y="previsto", log_x=True, log_y=True, height=300, labels={"viirs": "VIIRS observado", "previsto": "Previsto a partir do MODIS"})
        mx = np.logspace(0, np.log10(max(cv["viirs"].max(), 10)), 20)
        fig.add_trace(go.Scatter(x=mx, y=mx, mode="lines", line=dict(color="black", dash="dash"), showlegend=False))
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    q05, q95 = R["info"].get("q05", 0), R["info"].get("q95", 0)
    if not (np.isfinite(q05) and np.isfinite(q95)):
        st.markdown("Sem meses de validação suficientes para estimar o intervalo de 90% neste recorte.")
    else:
        st.markdown(f"Intervalo de 90% aplicado aos meses estimados: de **{100 * (np.exp(q05) - 1):+.0f}%** a **{100 * (np.exp(q95) - 1):+.0f}%** "
                    "em torno do valor previsto (quantis dos resíduos logarítmicos da validação).")
    st.subheader("4. Sensibilidade ao tamanho da grade e à janela temporal (Brasil, Aqua × S-NPP)")
    st.dataframe(sensibilidade_tabela().round(2), hide_index=True, width="stretch")
    st.caption("Em células pequenas e janelas curtas, os sensores frequentemente discordam sobre onde há fogo. Por isso a harmonização "
               "é feita sobre contagens agregadas por região e mês, e não foco a foco.")
    st.subheader("5. Regras de construção da série")
    st.markdown(
        "- **Sem dupla contagem:** em cada mês usa-se um único sensor — VIIRS observado quando tem ≥ 80% dos dias com dados; caso contrário, MODIS harmonizado. Nunca se somam os dois.\n"
        "- **Sem dados ≠ zero:** um dia em que o satélite não registrou nenhum foco em todo o Brasil é tratado como ausência de dados. Meses com menos de 80% de dias observados não entram na calibração.\n"
        "- **Série MODIS homogênea:** por padrão usa-se só o Aqua (desde jul/2002), que passa no mesmo horário do VIIRS S-NPP; misturar Terra antes da entrada do Aqua criaria outro salto artificial.\n"
        "- **Só fogo em vegetação:** detecções classificadas pelo FIRMS como vulcão, fonte estática ou offshore são excluídas.\n"
        "- **Unidade:** detecções equivalentes VIIRS — um ajuste estatístico entre contagens, não equivalência física entre sensores."
    )
    cob = R["serie"][["cob_modis", "cob_viirs"]]
    falhas = cob[((cob["cob_viirs"] > 0) & (cob["cob_viirs"] < dados.COBERTURA_MINIMA)) | ((cob["cob_modis"] > 0) & (cob["cob_modis"] < dados.COBERTURA_MINIMA))]
    if len(falhas):
        st.markdown("**Meses com cobertura incompleta de algum sensor** (fração de dias com dados):")
        st.dataframe((100 * falhas).round(0).rename(columns={"cob_modis": "MODIS %", "cob_viirs": "VIIRS %"}).reset_index()
                     .assign(periodo=lambda d: d["periodo"].dt.strftime("%m/%Y")), hide_index=True)


def pagina_analises():
    st.title(f"Análises · {R['nome']}")
    abas = st.tabs(["Tendência", "Sazonalidade", "Comparar regiões", "Décadas", "Meses críticos"])
    with abas[0]:
        c1, c2 = st.columns(2)
        ini = c1.number_input("Ano inicial", int(anual["ano"].min()), int(anual["ano"].max()) - 4, int(anual["ano"].min()), key="tend_ini")
        fim = c2.number_input("Ano final", int(ini) + 4, int(anual["ano"].max()), int(anual["ano"].max()), key="tend_fim")
        t = ind.tendencia(anual, ini, fim)
        sub = anual[anual["ano"].between(ini, fim)]
        fig = go.Figure(go.Bar(x=sub["ano"], y=sub["valor"], marker_color="#F97316", name="Total anual",
                               error_y=dict(type="data", symmetric=False, array=sub["sup"] - sub["valor"], arrayminus=sub["valor"] - sub["inf"])))
        if not np.isnan(t["inclinacao"]):
            med_x, med_y = sub["ano"].median(), sub["valor"].median()
            fig.add_trace(go.Scatter(x=sub["ano"], y=med_y + t["inclinacao"] * (sub["ano"] - med_x), name="Theil-Sen", line=dict(color="black", dash="dash")))
        fig.update_layout(height=340, yaxis_title=UNIDADE, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.markdown(ind.texto_tendencia(t))
        st.dataframe(sub[["ano", "valor", "inf", "sup", "variacao_pct", "meses_estimados"]].round(1), hide_index=True, width="stretch")
    with abas[1]:
        saz = ind.sazonalidade(tab, ss["ref_ini"], ss["ref_fim"])
        ano_s = st.selectbox("Destacar ano", sorted(validos["ano"].unique(), reverse=True), key="saz_ano")
        atual = validos[validos["ano"] == ano_s].set_index("mes")["valor"].reindex(range(1, 13))
        fig = go.Figure([go.Scatter(x=ind.MESES, y=saz["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"),
                         go.Scatter(x=ind.MESES, y=saz["p10"], fill="tonexty", fillcolor="rgba(249,115,22,0.2)", line=dict(width=0), name="P10–P90"),
                         go.Scatter(x=ind.MESES, y=saz["mediana"], line=dict(color="#9A3412"), name="Mediana"),
                         go.Scatter(x=ind.MESES, y=atual, line=dict(color="#1D4ED8", width=3), mode="lines+markers", name=str(ano_s))])
        fig.update_layout(height=360, yaxis_title=UNIDADE, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Faixa e mediana calculadas em {ss['ref_ini']}–{ss['ref_fim']}. Variações dentro da faixa são normais para a estação.")
    with abas[2]:
        modo = st.radio("Normalização", ["Densidade (por 1.000 km²)", "Índice (média de referência = 100)"], horizontal=True, key="cmp_norm")
        ab = anuais_biomas(ss["modis"], ss["metodo"], bool(ss["conf"]))
        linhas = []
        for b, a in ab.items():
            if a.empty:
                continue
            if modo.startswith("Densidade"):
                y = 1000 * a["valor"] / dados.area_km2("Bioma", b)
            else:
                ref = a[a["ano"].between(ss["ref_ini"], ss["ref_fim"])]["valor"].mean()
                y = 100 * a["valor"] / ref
            linhas.append(pd.DataFrame({"ano": a["ano"], "valor": y, "Bioma": b}))
        df = pd.concat(linhas)
        fig = px.line(df, x="ano", y="valor", color="Bioma", markers=True, height=380, line_dash="Bioma",
                      labels={"valor": "detecções / 1.000 km² / ano" if modo.startswith("Densidade") else "índice (ref = 100)"})
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("A densidade divide pela área total do bioma (não pela área efetivamente observada sem nuvens). "
                   "O índice compara cada bioma com o próprio histórico, útil para biomas de tamanhos muito diferentes.")
    with abas[3]:
        dec = validos.copy()
        dec["Período"] = pd.cut(dec["ano"], [2002, 2012, 2022, 2030], labels=["2003–2012", "2013–2022", "2023–2025"])
        g = dec.groupby(["Período", "mes"], observed=True)["valor"].mean().reset_index()
        g["mes"] = g["mes"].map(ind.nome_mes)
        fig = px.bar(g, x="mes", y="valor", color="Período", barmode="group", height=360,
                     color_discrete_sequence=["#FDBA74", "#EA580C", "#7C2D12"], labels={"valor": f"média mensal ({UNIDADE})", "mes": "Mês"})
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("2003–2012 é quase todo estimado a partir do MODIS (com incerteza); 2013 em diante é VIIRS observado.")
    with abas[4]:
        crit = ind.meses_criticos_por_ano(validos)
        fig = px.bar(crit, x="ano", y="meses_muito_acima", height=300, labels={"meses_muito_acima": "meses ▲▲ (≥ P90)", "ano": "Ano"},
                     color_discrete_sequence=["#B91C1C"])
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.markdown(f"Maior sequência de meses consecutivos acima do P75: **{ind.persistencia(validos)} meses**.")
        st.caption("Regra: um mês é 'muito acima' quando supera o percentil 90 do mesmo mês nos anos de referência (excluindo o próprio ano). "
                   "Comparar com o mesmo mês evita confundir a estação seca normal com anomalia. Isto é descrição histórica, não previsão de risco.")


def pagina_assistente():
    st.title("Assistente de perguntas")
    st.caption("Respostas calculadas sobre os dados carregados, para o recorte e o método escolhidos na barra lateral. "
               "O assistente não inventa números: cada resposta mostra o cálculo usado.")
    ctx = ast_.Contexto(regiao=R["nome"], tab=validos, anual=anual, ref_ini=ss["ref_ini"], ref_fim=ss["ref_fim"], validacao=valid,
                        metodo=ss["metodo"], anuais_por_regiao=anuais_biomas(ss["modis"], ss["metodo"], bool(ss["conf"])))
    cols = st.columns(4)
    escolhida = None
    for i, ex in enumerate(ast_.EXEMPLOS):
        if cols[i % 4].button(ex, key=f"ex{i}", width="stretch"):
            escolhida = ex
    with st.form("pergunta", clear_on_submit=True):
        txt = st.text_input("Sua pergunta", placeholder="Ex.: Qual foi o mês com maior atividade de fogo nesta região?")
        if st.form_submit_button("Perguntar") and txt.strip():
            escolhida = txt.strip()
    if escolhida:
        r = ast_.responder(escolhida, ctx)
        ss["historico"].insert(0, {"pergunta": escolhida, "regiao": R["nome"], "resposta": r})
    for item in ss["historico"][:10]:
        with st.chat_message("user"):
            st.write(f"{item['pergunta']}  \n_{item['regiao']}_")
        with st.chat_message("assistant"):
            r = item["resposta"]
            st.write(r.texto)
            st.caption(f"Como calculei: {r.metodo}")
            if r.tabela is not None and not r.tabela.empty:
                st.dataframe(r.tabela.round(1), hide_index=True, width="stretch")


def pagina_relatorios():
    st.title("Relatórios e dados abertos")
    md = relatorio.resumo(R["nome"], validos, anual, valid, METODOS_USO[ss["metodo"]], ss["ref_ini"], ss["ref_fim"], ss["metodo"])
    c = st.columns(3)
    c[0].download_button("Relatório resumido (PDF)", relatorio.pdf(md), file_name=f"firesync_{ss['regiao']}.pdf", mime="application/pdf")
    c[1].download_button("Relatório resumido (Markdown)", md.encode("utf-8"), file_name=f"firesync_{ss['regiao']}.md", mime="text/markdown")
    with c[2]:
        baixar_csv(tab, f"firesync_mensal_{ss['regiao']}.csv", "Série mensal harmonizada (CSV)")
    c = st.columns(3)
    with c[0]:
        baixar_csv(anual, f"firesync_anual_{ss['regiao']}.csv", "Totais anuais (CSV)")
    with c[1]:
        baixar_csv(valid.drop(columns=["codigo"]), f"firesync_validacao_{ss['regiao']}.csv", "Validação dos métodos (CSV)")
    with c[2]:
        baixar_csv(R["serie"].reset_index(), f"firesync_sensores_brutos_{ss['regiao']}.csv", "Contagens brutas por sensor (CSV)")
    st.caption("Gráficos podem ser exportados como PNG pelo ícone de câmera que aparece ao passar o mouse sobre cada gráfico.")
    st.divider()
    st.markdown(md)


def pagina_aprenda():
    st.title("Aprenda: MODIS, VIIRS e focos de calor")
    st.markdown("""
| | MODIS (Terra e Aqua) | VIIRS (S-NPP) |
|---|---|---|
| Em operação | Terra desde 2000, Aqua desde 2002 | desde janeiro de 2012 |
| Resolução do produto de fogo | 1 km | 375 m |
| Horário de passagem (equador) | Terra ~10h30 e ~22h30; Aqua ~13h30 e ~1h30 (ambos derivando desde 2020–2022) | ~13h30 e ~1h30 |
| Sensibilidade | detecta fogos maiores ou mais quentes | detecta fogos menores e mais fracos |
| Detecções no Brasil (Aqua × S-NPP, 2012–2025) | 1 | cerca de 6 a 7 vezes mais |

**Foco de calor** é um pixel em que o algoritmo identificou fogo ativo no momento da passagem do satélite.
Um único incêndio pode gerar dezenas de focos; um fogo pequeno ou sob nuvens pode não gerar nenhum.

**Incêndio (evento)** é um fogo contínuo no espaço e no tempo. Contar incêndios exige agrupar focos (por exemplo, por proximidade e dias consecutivos) — não é feito neste protótipo.

**Área queimada** é a superfície afetada, medida por produtos próprios (como o MODIS MCD64A1). Não pode ser deduzida da contagem de focos.

**FRP (potência radiativa do fogo)** é a energia emitida pelo fogo no instante da detecção, em megawatts. Indica intensidade, não área nem duração.

### Por que não basta juntar os dois sensores?
Como o VIIRS enxerga mais, uma série "MODIS até 2011 + VIIRS depois" mostraria um aumento falso de várias vezes em 2012.
Somar os dois no período em que ambos operam contaria o mesmo fogo duas vezes. A harmonização estima, com os anos de
sobreposição, quanto o VIIRS teria registrado antes de 2012 — com um intervalo de incerteza — e usa o VIIRS observado depois.

### O que os dados permitem e o que não permitem
- Permitem: comparar meses e anos, identificar estação do fogo, anomalias, tendências e concentrações espaciais de detecções.
- Não permitem diretamente: número de incêndios, área queimada, emissões, causa do fogo ou previsão de risco.
- Nuvens e fumaça escondem focos; isso varia por região e estação e não é corrigido aqui.
""")
    st.subheader("Fontes")
    for f in relatorio.FONTES:
        st.markdown(f"- {f}")


{"Início": pagina_inicio, "Calendário": pagina_calendario, "Mapa": pagina_mapa, "Harmonização": pagina_harmonizacao,
 "Análises": pagina_analises, "Assistente": pagina_assistente, "Relatórios": pagina_relatorios, "Aprenda": pagina_aprenda}[pagina]()
st.divider()
st.caption("FireSync · protótipo para o NASA Space Apps Challenge 2026 · dados NASA FIRMS (MODIS C6.1 e VIIRS S-NPP 375 m), limites IBGE/geobr. "
           "Não é um sistema de alerta operacional.")
