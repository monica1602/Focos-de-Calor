"""Leitura das tabelas agregadas e montagem das séries mensais por sensor."""
from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd

PASTA_DADOS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
MODIS_OPCOES = {"Aqua (13h30, recomendado)": ("Aqua",), "Terra + Aqua": ("Terra", "Aqua")}
VIIRS_SAT = "S-NPP"
COBERTURA_MINIMA = 0.8
BIOMAS = ["Amazônia", "Cerrado", "Caatinga", "Mata Atlântica", "Pantanal", "Pampa"]


def _ler(nome: str, pasta: str | None = None) -> pd.DataFrame:
    return pd.read_parquet(os.path.join(pasta or PASTA_DADOS, nome))


@lru_cache(maxsize=4)
def mensal(pasta: str | None = None) -> pd.DataFrame:
    return _ler("mensal.parquet", pasta)


@lru_cache(maxsize=4)
def diario(pasta: str | None = None) -> pd.DataFrame:
    df = _ler("diario.parquet", pasta)
    df["data"] = pd.to_datetime(df["data"])
    return df


@lru_cache(maxsize=4)
def grade(pasta: str | None = None) -> pd.DataFrame:
    return _ler("grade_025.parquet", pasta)


@lru_cache(maxsize=4)
def sensibilidade(pasta: str | None = None) -> pd.DataFrame:
    return _ler("sensibilidade_grade.parquet", pasta)


@lru_cache(maxsize=4)
def regioes(pasta: str | None = None) -> pd.DataFrame:
    return pd.read_csv(os.path.join(pasta or PASTA_DADOS, "regioes.csv"))


@lru_cache(maxsize=4)
def geojson(nome: str, pasta: str | None = None) -> dict:
    with open(os.path.join(pasta or PASTA_DADOS, nome), encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=4)
def cobertura(pasta: str | None = None) -> pd.DataFrame:
    """Fração de dias de cada mês com dados de cada satélite (dia sem nenhum foco no Brasil = sem dados)."""
    obs = _ler("dias_observados.parquet", pasta)
    obs["data"] = pd.to_datetime(obs["data"])
    obs["periodo"] = obs["data"].dt.to_period("M").dt.to_timestamp()
    cov = obs.groupby(["satelite", "periodo"]).size().rename("dias_obs").reset_index()
    cov["dias_mes"] = cov["periodo"].dt.days_in_month
    cov["cobertura"] = cov["dias_obs"] / cov["dias_mes"]
    return cov


def nome_regiao(tipo: str, regiao: str) -> str:
    if tipo == "UF":
        r = regioes()
        nome = r.loc[(r["regiao_tipo"] == "UF") & (r["regiao"] == regiao), "uf_nome"]
        return f"{nome.iloc[0]} ({regiao})" if len(nome) else regiao
    return regiao


def area_km2(tipo: str, regiao: str) -> float | None:
    r = regioes()
    v = r.loc[(r["regiao_tipo"] == tipo) & (r["regiao"] == regiao), "area_km2"]
    return float(v.iloc[0]) if len(v) else None


def _pivot_sensores(df: pd.DataFrame, modis_sats: tuple[str, ...], alta_conf: bool) -> pd.DataFrame:
    col = "n_alta_conf" if alta_conf else "n_focos"
    df = df.assign(periodo=pd.to_datetime(dict(year=df["ano"], month=df["mes"], day=1)))
    df = df.assign(sensor=np.where(df["satelite"] == VIIRS_SAT, "viirs", np.where(df["satelite"].isin(modis_sats), "modis", None)))
    df = df[df["sensor"].notna()]
    agg = df.groupby(["periodo", "sensor"]).agg(n=(col, "sum"), alta=("n_alta_conf", "sum"), frp=("frp_soma", "sum"), tot=("n_focos", "sum"))
    agg = agg.unstack("sensor")
    out = pd.DataFrame(index=agg.index)
    for s in ("modis", "viirs"):
        out[s] = agg["n"][s] if ("n", s) in agg.columns else np.nan
        out[f"{s}_frac_alta"] = (agg["alta"][s] / agg["tot"][s]) if ("n", s) in agg.columns else np.nan
        out[f"{s}_frp_medio"] = (agg["frp"][s] / agg["tot"][s]) if ("n", s) in agg.columns else np.nan
    return out


def aplicar_cobertura(serie: pd.DataFrame, modis_sats: tuple[str, ...]) -> pd.DataFrame:
    """Completa meses sem detecção com zero quando o sensor operou e marca meses sem dados como NaN."""
    cov = cobertura()
    piv = cov.pivot(index="periodo", columns="satelite", values="cobertura")
    inicio = piv.index.min()
    fim = piv.index.max()
    idx = pd.date_range(inicio, fim, freq="MS")
    piv = piv.reindex(idx).fillna(0.0)
    s = serie.reindex(idx)
    # Para Terra + Aqua, exige os dois satélites operando para manter a série homogênea.
    cov_modis = piv[list(modis_sats)].min(axis=1) if all(m in piv for m in modis_sats) else pd.Series(0.0, index=idx)
    cov_viirs = piv[VIIRS_SAT] if VIIRS_SAT in piv else pd.Series(0.0, index=idx)
    s["cob_modis"] = cov_modis
    s["cob_viirs"] = cov_viirs
    for sensor, cobc in (("modis", "cob_modis"), ("viirs", "cob_viirs")):
        operou = s[cobc] > 0
        s.loc[operou & s[sensor].isna(), sensor] = 0.0
        s.loc[~operou, sensor] = np.nan
        s[f"{sensor}_valido"] = s[cobc] >= COBERTURA_MINIMA
    s.index.name = "periodo"
    return s


def serie_regiao(tipo: str, regiao: str, modis_sats=("Aqua",), alta_conf: bool = False) -> pd.DataFrame:
    df = mensal()
    df = df[(df["regiao_tipo"] == tipo) & (df["regiao"] == regiao)]
    return aplicar_cobertura(_pivot_sensores(df, tuple(modis_sats), alta_conf), tuple(modis_sats))


def celulas_area(lat: float, lon: float, raio_km: float) -> pd.DataFrame:
    g = grade()
    cel = g[["lat", "lon"]].drop_duplicates()
    dlat = np.radians(cel["lat"] - lat)
    dlon = np.radians(cel["lon"] - lon)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat)) * np.cos(np.radians(cel["lat"])) * np.sin(dlon / 2) ** 2
    dist = 2 * 6371 * np.arcsin(np.sqrt(a))
    return cel[dist <= raio_km]


def area_celulas_circulo(lat: float, lon: float, raio_km: float, passo: float = 0.25) -> float:
    """Área (km²) de todas as células da grade cujo centro está no raio, com ou sem detecções."""
    dlat = raio_km / 111.2 + passo
    dlon = dlat / max(np.cos(np.radians(lat)), 0.1)
    la = np.arange(np.floor((lat - dlat) / passo), np.ceil((lat + dlat) / passo) + 1) * passo + passo / 2
    lo = np.arange(np.floor((lon - dlon) / passo), np.ceil((lon + dlon) / passo) + 1) * passo + passo / 2
    glat, glon = np.meshgrid(la, lo)
    a = np.sin(np.radians(glat - lat) / 2) ** 2 + np.cos(np.radians(lat)) * np.cos(np.radians(glat)) * np.sin(np.radians(glon - lon) / 2) ** 2
    dentro = 2 * 6371 * np.arcsin(np.sqrt(a)) <= raio_km
    return float(((passo * 111.2) ** 2 * np.cos(np.radians(glat[dentro]))).sum())


def serie_area(lat: float, lon: float, raio_km: float, modis_sats=("Aqua",), alta_conf: bool = False) -> pd.DataFrame:
    """Série de uma área circular aproximada pelas células de 0,25° cujo centro está dentro do raio."""
    cel = celulas_area(lat, lon, raio_km)
    g = grade().merge(cel, on=["lat", "lon"])
    g = g.assign(n_noite=0)
    return aplicar_cobertura(_pivot_sensores(g, tuple(modis_sats), alta_conf), tuple(modis_sats))
