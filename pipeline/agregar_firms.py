"""Agrega os arquivos anuais por país do NASA FIRMS (MODIS C6.1 e VIIRS S-NPP 375 m)
em tabelas pequenas usadas pelo aplicativo FireSync.

Uso:
    python pipeline/agregar_firms.py --bruto ~/fire_raw --saida data

Entradas esperadas em --bruto (baixadas de https://firms.modaps.eosdis.nasa.gov/data/country/):
    modis_<ANO>_Brazil.csv, viirs-snpp_<ANO>_Brazil.csv
    biomes_2019_simplified.parquet, states_2020_simplified.parquet (geobr / IBGE)
"""
from __future__ import annotations

import argparse
import glob
import os

import geopandas as gpd
import numpy as np
import pandas as pd

SAT_MAP = {"Terra": "Terra", "Aqua": "Aqua", "N": "S-NPP"}
GRADE_MAPA = 0.25
GRADES_SENSIBILIDADE = (0.25, 0.5, 1.0)


def ler_limites(pasta: str):
    biomas = gpd.read_parquet(os.path.join(pasta, "biomes_2019_simplified.parquet"))
    biomas = biomas[biomas["name_biome"] != "Sistema Costeiro"][["name_biome", "geometry"]]
    biomas = biomas.rename(columns={"name_biome": "bioma"}).to_crs(4326)
    ufs = gpd.read_parquet(os.path.join(pasta, "states_2020_simplified.parquet"))
    ufs = ufs[["abbrev_state", "name_state", "geometry"]].rename(
        columns={"abbrev_state": "uf", "name_state": "uf_nome"}
    ).to_crs(4326)
    return biomas, ufs


def ler_csv(caminho: str) -> pd.DataFrame:
    cols = ["latitude", "longitude", "acq_date", "satellite", "confidence", "frp", "daynight", "type"]
    df = pd.read_csv(caminho, usecols=cols, dtype={"confidence": str, "satellite": str})
    df = df[df["type"] == 0]  # 0 = provável fogo em vegetação (exclui vulcões, fontes estáticas e offshore)
    df["satelite"] = df["satellite"].map(SAT_MAP)
    df = df[df["satelite"].notna()]
    conf = df["confidence"]
    if df["satelite"].iloc[0] == "S-NPP":
        df["alta_conf"] = conf.isin(["h", "n"])  # VIIRS: nominal ou alta
    else:
        df["alta_conf"] = pd.to_numeric(conf, errors="coerce") >= 30  # MODIS: nominal (30-79) ou alta (>=80)
    df["data"] = pd.to_datetime(df["acq_date"])
    df["noite"] = df["daynight"] == "N"
    return df.drop(columns=["acq_date", "satellite", "confidence", "daynight", "type"])


def atribuir_regioes(df: pd.DataFrame, biomas, ufs) -> pd.DataFrame:
    pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]), crs=4326)
    pts = gpd.sjoin(pts, ufs[["uf", "geometry"]], how="left", predicate="within").drop(columns="index_right")
    pts = gpd.sjoin(pts, biomas, how="left", predicate="within").drop(columns="index_right")
    pts = pts[~pts.index.duplicated(keep="first")]
    out = pd.DataFrame(pts.drop(columns="geometry"))
    return out[out["uf"].notna() | out["bioma"].notna()]


def agregar_mensal(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(ano=df["data"].dt.year, mes=df["data"].dt.month)
    partes = []
    for tipo, col in (("Brasil", None), ("Bioma", "bioma"), ("UF", "uf")):
        chave = ["ano", "mes", "satelite"] + ([col] if col else [])
        sub = df if col is None else df[df[col].notna()]
        g = sub.groupby(chave).agg(
            n_focos=("latitude", "size"),
            n_alta_conf=("alta_conf", "sum"),
            n_noite=("noite", "sum"),
            frp_soma=("frp", "sum"),
        ).reset_index()
        g["regiao_tipo"] = tipo
        g["regiao"] = "Brasil" if col is None else g.pop(col)
        partes.append(g)
    return pd.concat(partes, ignore_index=True)


def agregar_diario(df: pd.DataFrame) -> pd.DataFrame:
    partes = []
    for tipo, col in (("Brasil", None), ("Bioma", "bioma"), ("UF", "uf")):
        chave = ["data", "satelite"] + ([col] if col else [])
        sub = df if col is None else df[df[col].notna()]
        g = sub.groupby(chave).size().rename("n_focos").reset_index()
        g["regiao_tipo"] = tipo
        g["regiao"] = "Brasil" if col is None else g.pop(col)
        partes.append(g)
    return pd.concat(partes, ignore_index=True)


def agregar_grade(df: pd.DataFrame, passo: float) -> pd.DataFrame:
    lat = (np.floor(df["latitude"] / passo) * passo + passo / 2).round(4)
    lon = (np.floor(df["longitude"] / passo) * passo + passo / 2).round(4)
    g = df.assign(lat=lat, lon=lon, ano=df["data"].dt.year, mes=df["data"].dt.month)
    return g.groupby(["ano", "mes", "satelite", "lat", "lon"]).agg(
        n_focos=("latitude", "size"), n_alta_conf=("alta_conf", "sum"), frp_soma=("frp", "sum")
    ).reset_index()


def dias_observados(df: pd.DataFrame) -> pd.DataFrame:
    """Um dia é considerado observado por um satélite quando há ao menos uma detecção no Brasil.
    Dias sem nenhum registro nacional são tratados como 'sem dados', não como zero."""
    return df.groupby(["satelite", "data"]).size().rename("n_brasil").reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bruto", default=os.path.expanduser("~/fire_raw"))
    ap.add_argument("--saida", default="data")
    args = ap.parse_args()
    biomas, ufs = ler_limites(args.bruto)
    os.makedirs(args.saida, exist_ok=True)

    mensal, diario, grade, obs = [], [], [], []
    sens = {p: [] for p in GRADES_SENSIBILIDADE}
    arquivos = sorted(glob.glob(os.path.join(args.bruto, "modis_*_Brazil.csv"))) + sorted(
        glob.glob(os.path.join(args.bruto, "viirs-snpp_*_Brazil.csv"))
    )
    for arq in arquivos:
        df = ler_csv(arq)
        if df.empty:
            continue
        df = atribuir_regioes(df, biomas, ufs)
        mensal.append(agregar_mensal(df))
        diario.append(agregar_diario(df))
        grade.append(agregar_grade(df, GRADE_MAPA))
        obs.append(dias_observados(df))
        if df["data"].dt.year.min() >= 2012:
            for p in GRADES_SENSIBILIDADE:
                sens[p].append(agregar_grade(df[df["satelite"].isin(["Aqua", "S-NPP"])], p).assign(passo=p))
        print(f"{os.path.basename(arq)}: {len(df):,} focos")

    pd.concat(mensal).to_parquet(os.path.join(args.saida, "mensal.parquet"), index=False)
    pd.concat(diario).to_parquet(os.path.join(args.saida, "diario.parquet"), index=False)
    pd.concat(grade).to_parquet(os.path.join(args.saida, "grade_025.parquet"), index=False)
    pd.concat(obs).to_parquet(os.path.join(args.saida, "dias_observados.parquet"), index=False)

    linhas = []
    for p, partes in sens.items():
        g = pd.concat(partes)
        g = g.groupby(["passo", "ano", "mes", "satelite", "lat", "lon"])["n_focos"].sum().unstack("satelite")
        g = g.reindex(columns=["Aqua", "S-NPP"]).fillna(0).reset_index()
        linhas.append(g)
    pd.concat(linhas).to_parquet(os.path.join(args.saida, "sensibilidade_grade.parquet"), index=False)

    eq = "+proj=aea +lat_1=-2 +lat_2=-22 +lat_0=-12 +lon_0=-54 +datum=WGS84"
    reg = [("Brasil", "Brasil", float(ufs.to_crs(eq).area.sum() / 1e6))]
    reg += [("Bioma", b, float(a / 1e6)) for b, a in zip(biomas["bioma"], biomas.to_crs(eq).area)]
    reg += [("UF", u, float(a / 1e6)) for u, a in zip(ufs["uf"], ufs.to_crs(eq).area)]
    pd.DataFrame(reg, columns=["regiao_tipo", "regiao", "area_km2"]).merge(
        ufs[["uf", "uf_nome"]].rename(columns={"uf": "regiao"}), how="left"
    ).to_csv(os.path.join(args.saida, "regioes.csv"), index=False)

    simp = biomas.copy()
    simp["geometry"] = simp.geometry.simplify(0.05, preserve_topology=True)
    simp.to_file(os.path.join(args.saida, "biomas.geojson"), driver="GeoJSON", COORDINATE_PRECISION=3)
    simp_uf = ufs.copy()
    simp_uf["geometry"] = simp_uf.geometry.simplify(0.05, preserve_topology=True)
    simp_uf.to_file(os.path.join(args.saida, "ufs.geojson"), driver="GeoJSON", COORDINATE_PRECISION=3)


if __name__ == "__main__":
    main()
