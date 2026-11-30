# FireSync — Calendário Inteligente de Queimadas

Protótipo para o desafio **Harmonização de Focos de Calor do MODIS e do VIIRS** (NASA Space Apps Challenge 2026).
O site reúne em um único aplicativo Streamlit uma série histórica **contínua e comparável** de focos de calor no Brasil
desde 2002, um calendário de anomalias, um mapa interativo e a validação estatística da harmonização entre sensores.

> Focos de calor são pixels com fogo ativo na passagem do satélite. Não são número de incêndios, área queimada nem
> emissões. A série harmonizada é expressa em **detecções equivalentes VIIRS** e não é um sistema de alerta operacional.

## Executar

```bash
pip install -r requirements.txt
streamlit run app.py
```

Os agregados já processados estão em `data/` (~17 MB), então o site abre sem baixar os dados brutos.

## Páginas

| Página | Conteúdo |
|---|---|
| Início | Série harmonizada com intervalo de 90%, totais anuais, tendência e estação do fogo |
| Calendário | Calendário mensal, matriz de anomalias por percentil, calendário diário, comparação de períodos |
| Mapa | Grade de 0,25° por sensor, ano e mês; diferença entre períodos; exportação GeoJSON/CSV |
| Harmonização | Comparação de 5 métodos, fator mensal com bootstrap, estabilidade do fator, viés por atividade, sensibilidade à grade |
| Análises | Tendências (Theil-Sen, Mann-Kendall), sazonalidade, biomas, décadas, meses críticos |
| Assistente | Perguntas em linguagem natural respondidas só com números calculados dos dados |
| Relatórios | Exportação em Markdown, PDF e CSV |
| Aprenda | Conceitos, limitações e fontes |

Filtros na barra lateral: Brasil, bioma, UF ou área personalizada (lat/lon + raio), MODIS Aqua ou Terra+Aqua,
método de harmonização, período de referência e confiança. A URL guarda o recorte para compartilhar a análise.

## Metodologia

1. **Dados**: NASA FIRMS, arquivos anuais por país — MODIS C6.1 (1 km, 2000–2025) e VIIRS S-NPP (375 m, 2012–2025).
   Apenas `type = 0` (exclui vulcões, fontes estáticas e offshore). Confiança alta/nominal: MODIS ≥ 30, VIIRS `n`/`h`.
2. **Agregação**: por mês × região (biomas IBGE 2019 e UFs 2020 via geobr), por dia e em grade de 0,25°.
3. **Cobertura**: um mês só é válido se o sensor operou em ≥ 80% dos dias; caso contrário é “sem dados” (não zero).
4. **Harmonização** (calibrada nos meses de sobreposição 2012–2025):
   - A — fator global VIIRS/MODIS da região;
   - B — fator por mês do ano com encolhimento para o fator global (**recomendado**);
   - C — regressão log-log;
   - D — Gradient Boosting com perda de Poisson;
   - comparação com MODIS bruto e índice relativo (percentis) nas anomalias.
5. **Série final**: VIIRS observado quando válido; MODIS harmonizado só antes do VIIRS ou em falhas dele. Nunca soma os
   dois sensores, evitando dupla contagem.
6. **Validação**: validação cruzada deixando um ano inteiro de fora, teste temporal (treino ≤ 2018, teste > 2018),
   MAE, RMSE, viés, correlação log, erro anual; bootstrap por blocos anuais; tendência do fator; sensibilidade a
   grades de 0,1°–1°. O intervalo de 90% das estimativas vem dos resíduos logarítmicos da validação.
7. **Anomalias**: percentil de cada mês em relação ao mesmo mês do período de referência (excluindo o próprio ano),
   com símbolos ▲▲ ▲ ● ▼ ▼▼ ○ para não depender só de cores.

## Limitações

- Deriva orbital do Terra/Aqua após 2020 e mudanças de algoritmo podem alterar o fator ao longo do tempo.
- Nuvens, fumaça e ângulo de visada afetam os dois sensores de forma diferente e não são modelados pixel a pixel.
- Regiões com pouca atividade têm anomalias percentuais instáveis (sinalizadas na interface).

## Reprocessar os dados

```bash
pip install -r requirements-pipeline.txt
# baixe de https://firms.modaps.eosdis.nasa.gov/country/ os CSVs anuais do Brasil
# (modis_<ano>_Brazil.csv e viirs-snpp_<ano>_Brazil.csv) e os limites do geobr para uma pasta
python pipeline/agregar_firms.py --help
```

## Testes

```bash
pip install pytest
python -m pytest -q
```

## Fontes

- NASA FIRMS — MODIS C6.1 e VIIRS S-NPP 375 m Active Fire: https://firms.modaps.eosdis.nasa.gov/
- Limites de biomas e estados: IBGE, via geobr/Ipea (https://github.com/ipea/geobr)
