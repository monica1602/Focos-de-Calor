"""Relatório resumido em Markdown e PDF."""
from __future__ import annotations

import pandas as pd
from fpdf import FPDF

from . import indicadores as ind

FONTES = [
    "NASA FIRMS - arquivos anuais por país (MODIS C6.1 MCD14ML e VIIRS S-NPP 375 m VNP14IMGML): "
    "https://firms.modaps.eosdis.nasa.gov/country/",
    "IBGE / geobr (Ipea) - limites de biomas (2019) e unidades da federação (2020).",
]


def resumo(regiao: str, tab: pd.DataFrame, anual: pd.DataFrame, validacao: pd.DataFrame, metodo_nome: str,
           ref_ini: int, ref_fim: int, metodo: str) -> str:
    validos = tab[tab["valor"].notna()]
    pico = validos.loc[validos["valor"].idxmax()]
    ult = validos.iloc[-1]
    t = ind.tendencia(anual)
    esc = validacao[validacao["codigo"] == metodo].iloc[0]
    sem = validacao[validacao["codigo"] == "sem"].iloc[0]
    criticos = validos[validos["classe"] == "Muito acima"]
    linhas = [
        f"# FireSync - Relatório resumido: {regiao}",
        "",
        f"Unidade: detecções equivalentes VIIRS S-NPP (375 m). Método de harmonização: {metodo_nome}. "
        f"Período de referência das anomalias: {ref_ini}-{ref_fim}.",
        "",
        "## Indicadores",
        f"- Série de {validos['periodo'].min():%m/%Y} a {validos['periodo'].max():%m/%Y}; "
        f"{int((validos['fonte'] == 'MODIS harmonizado').sum())} meses estimados a partir do MODIS e "
        f"{int((validos['fonte'] == 'VIIRS observado').sum())} meses observados pelo VIIRS.",
        f"- Mês de maior atividade: {ind.nome_mes(pico['mes'], True)} de {int(pico['ano'])} ({ind.fmt(pico['valor'])}).",
        f"- Mês mais recente: {ind.nome_mes(ult['mes'], True)} de {int(ult['ano'])} ({ind.fmt(ult['valor'])}), "
        f"percentil {ind.fmt(ult['percentil'])}, classe {ult['classe']}.",
        f"- Meses classificados como 'Muito acima' (>= P90 do mesmo mês): {len(criticos)}.",
        f"- {ind.texto_tendencia(t)}",
        "",
        "## Validação da harmonização (deixando um ano de fora)",
        f"- Viés do método escolhido: {ind.fmt(esc['Viés %'], 1)}%; erro anual mediano: {ind.fmt(esc['Erro anual mediano %'], 1)}%.",
        f"- Sem harmonização o MODIS bruto teria viés de {ind.fmt(sem['Viés %'], 1)}% em relação ao VIIRS.",
        "",
        "## Limitações",
        "- Focos de calor são detecções de pixels com fogo ativo no momento da passagem do satélite; não equivalem a "
        "número de incêndios nem a área queimada.",
        "- A harmonização é um ajuste estatístico entre contagens no período de sobreposição (2012 em diante), "
        "não uma equivalência física entre sensores.",
        "- Nuvens, fumaça e horário de passagem afetam as detecções. Os resultados não são previsões nem alertas operacionais.",
        "",
        "## Fontes",
        *[f"- {f}" for f in FONTES],
    ]
    return "\n".join(linhas)


def _latin1(txt: str) -> str:
    return txt.replace("–", "-").replace("—", "-").replace("≥", ">=").replace("≤", "<=").encode("latin-1", "replace").decode("latin-1")


def pdf(markdown: str) -> bytes:
    doc = FPDF()
    doc.set_auto_page_break(True, margin=15)
    doc.add_page()
    for linha in markdown.splitlines():
        txt = _latin1(linha)
        if txt.startswith("# "):
            doc.set_font("Helvetica", "B", 15)
            doc.multi_cell(0, 8, txt[2:], new_x="LMARGIN", new_y="NEXT")
        elif txt.startswith("## "):
            doc.ln(2)
            doc.set_font("Helvetica", "B", 12)
            doc.multi_cell(0, 7, txt[3:], new_x="LMARGIN", new_y="NEXT")
        elif txt.strip() == "":
            doc.ln(2)
        else:
            doc.set_font("Helvetica", "", 10)
            doc.multi_cell(0, 5.5, txt, new_x="LMARGIN", new_y="NEXT")
    return bytes(doc.output())
