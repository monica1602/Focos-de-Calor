# FireSync — Calendário Inteligente de Queimadas

**Site publicado:** https://focos-de-calor.streamlit.app/

**Apresentação:** [PDF](apresentacao/FireSync_apresentacao.pdf) · [PowerPoint](apresentacao/FireSync_apresentacao.pptx) (22 slides com capturas reais do site)

**Vídeo:** [demonstração narrada do site](apresentacao/FireSync_video.mp4) (2 min 20 s)

Protótipo para o desafio **Harmonização de Focos de Calor do MODIS e do VIIRS** (NASA Space Apps Challenge 2026).
O FireSync é um aplicativo Streamlit que reúne:

- uma série histórica **contínua e comparável** de focos de calor no Brasil desde 2002;
- um calendário de anomalias;
- um mapa interativo;
- a validação estatística da harmonização entre os dois sensores.

> **Importante.** Focos de calor são pixels com fogo ativo no momento da passagem do satélite. Eles não são número de
> incêndios, área queimada nem emissões. A série harmonizada é expressa em **detecções equivalentes VIIRS**, uma
> unidade estatística, e não indica equivalência física entre os sensores. O FireSync não é um sistema de alerta
> operacional.

## Sumário

1. [O problema](#o-problema)
2. [Como usar o site](#como-usar-o-site)
3. [Executar localmente](#executar-localmente)
4. [Dados](#dados)
5. [Metodologia](#metodologia)
6. [Resultados da validação (Brasil)](#resultados-da-validação-brasil)
7. [Assistente](#assistente)
8. [Estrutura do código](#estrutura-do-código)
9. [Reprocessar os dados](#reprocessar-os-dados)
10. [Testes](#testes)
11. [Publicação](#publicação)
12. [Limitações](#limitações)
13. [Fontes](#fontes)

## O problema

O MODIS (satélites Terra e Aqua, desde 2000) tem pixels de cerca de **1 km**. O VIIRS (satélite S-NPP, desde 2012)
tem pixels de **375 m** e detecta fogos menores e mais fracos. Por isso ele registra várias vezes mais focos que o
MODIS no mesmo lugar e no mesmo mês.

Se a série for montada com MODIS até 2011 e VIIRS a partir de 2012, aparece um **salto artificial** em 2012, que
parece um aumento do fogo, mas é só a troca de sensor. Somar os dois sensores no período em que ambos operam também
é errado, porque conta o mesmo fogo duas vezes.

O FireSync usa os anos em que os dois sensores operam juntos (2012–2025) para estimar quantas detecções o VIIRS
teria registrado antes de existir. O resultado é uma única série, comparável do início ao fim.

## Como usar o site

### Barra lateral (vale para todas as páginas)

| Controle | O que faz |
|---|---|
| Navegação | Troca de página |
| Recorte | Brasil, um bioma, uma UF ou uma **área personalizada** (latitude, longitude e raio de 30 a 500 km) |
| MODIS de referência | **Aqua** (passagem às 13h30, mais próxima do VIIRS; recomendado) ou **Terra + Aqua** |
| Método de harmonização | Um dos métodos descritos em [Metodologia](#metodologia) |
| Período de referência | Anos usados como “normal” no cálculo das anomalias (padrão 2003–2022) |
| Só confiança nominal/alta | Remove as detecções de baixa confiança |

A barra lateral mostra também um **link da análise**. Esse trecho de URL guarda o recorte e os filtros, e serve para
compartilhar exatamente a mesma visão.

### Páginas

| Página | Conteúdo |
|---|---|
| **Início** | Série mensal harmonizada com a faixa de incerteza de 90% nos meses estimados, comparação com MODIS e VIIRS brutos, totais anuais, total do último ano, mês recorde, situação do último mês, densidade por 1.000 km² e um resumo com tendência, estação do fogo e sequências acima do normal |
| **Calendário** | Matriz ano × mês com cores **e símbolos** de anomalia; matriz de anomalias por percentil; calendário diário de um ano; comparação lado a lado de dois períodos |
| **Mapa** | Grade de 0,25° (cerca de 28 km) por sensor (VIIRS, Aqua ou Terra), anos e meses; modo **diferença entre períodos**; as 10 células com mais detecções; exportação em GeoJSON e CSV |
| **Harmonização** | Série ingênua × harmonizada; tabela comparando os métodos; dispersão MODIS × VIIRS; fator mensal com bootstrap; estabilidade do fator ao longo dos anos; viés por nível de atividade; previsto × observado; sensibilidade ao tamanho da grade |
| **Análises** | Tendência de Theil-Sen com teste de Mann-Kendall num intervalo de anos escolhido; sazonalidade; comparação entre biomas; décadas; meses críticos |
| **Assistente** | Perguntas em português respondidas só com números calculados a partir dos dados (veja [Assistente](#assistente)) |
| **Relatórios** | Relatório do recorte em **Markdown** e **PDF**; série mensal e totais anuais em **CSV** |
| **Aprenda** | Conceitos (foco × incêndio × área queimada × FRP), diferenças entre sensores, limitações e fontes |

### Como ler as anomalias

Cada mês é comparado com o **mesmo mês** dos anos do período de referência, sem incluir o próprio ano. O resultado é
um percentil, classificado assim:

| Percentil | Classe | Símbolo |
|---|---|---|
| ≥ 90 | Muito acima | ▲▲ |
| 75–90 | Acima | ▲ |
| 25–75 | Normal | ● |
| 10–25 | Abaixo | ▼ |
| < 10 | Muito abaixo | ▼▼ |
| — | Sem dados | ○ |

Os símbolos permitem ler o calendário sem depender de cores. Quando a mediana mensal da região é menor que 10
detecções, a anomalia é marcada como pouco confiável, porque poucas detecções a mais ou a menos mudam muito o
percentil.

## Executar localmente

Requer Python 3.10 ou mais recente.

```bash
git clone https://github.com/monica1602/Focos-de-Calor.git
cd Focos-de-Calor
pip install -r requirements.txt
streamlit run app.py
```

O site abre em http://localhost:8501. Os agregados já processados estão em `data/` (cerca de 17 MB), então não é
preciso baixar os dados brutos. A primeira abertura leva alguns segundos para carregar os arquivos; depois disso, as
trocas de recorte usam cache.

Dependências do site (`requirements.txt`): Streamlit, Pandas, NumPy, PyArrow, Plotly, SciPy, scikit-learn e fpdf2.

## Dados

### Fonte

NASA FIRMS, arquivos anuais por país (Brasil):

| Sensor | Produto | Resolução | Período usado | Arquivo |
|---|---|---|---|---|
| MODIS (Terra e Aqua) | Collection 6.1 | ~1 km | 2000–2025 | `modis_<ano>_Brazil.csv` |
| VIIRS (S-NPP) | 375 m Active Fire | 375 m | 2012–2025 | `viirs-snpp_<ano>_Brazil.csv` |

A opção recomendada, Aqua, começa em julho de 2002. Por isso a série padrão vai de 07/2002 a 12/2025. Com Terra + Aqua,
o MODIS começa em 2000.

### Filtros aplicados

- Só detecções com `type = 0` (fogo presumido em vegetação). Ficam de fora vulcões, outras fontes estáticas e
  detecções no mar.
- Confiança nominal/alta (opcional na barra lateral): MODIS com `confidence ≥ 30`; VIIRS com classe `n` ou `h`.

### Limites geográficos

Biomas (IBGE 2019) e UFs (IBGE 2020), versões simplificadas do pacote geobr/Ipea. Cada detecção é atribuída ao bioma
e à UF que contêm o ponto.

### Arquivos em `data/`

| Arquivo | Conteúdo |
|---|---|
| `mensal.parquet` | Contagens por ano, mês, satélite e região: total, alta confiança, noturnas e soma de FRP |
| `diario.parquet` | Contagens por dia, satélite e região (sem separação por confiança) |
| `grade_025.parquet` | Contagens e FRP por mês, satélite e célula de 0,25° |
| `dias_observados.parquet` | Dias com dados de cada satélite, usados para medir a cobertura |
| `sensibilidade_grade.parquet` | Contagens Aqua × S-NPP em grades de 0,1° a 1°, para a análise de sensibilidade |
| `regioes.csv` | Área (km²) de cada bioma e UF |
| `biomas.geojson`, `ufs.geojson` | Contornos simplificados para o mapa |

## Metodologia

### 1. Cobertura: zero não é ausência de dados

Um mês só é válido para um sensor se ele tiver dados em pelo menos **80% dos dias**. Um mês válido sem detecções
vale **zero**. Um mês sem cobertura suficiente fica como **“sem dados”**: não entra nas médias e aparece com ○ no
calendário.

### 2. Período de sobreposição

Os modelos são calibrados nos meses em que **os dois sensores** têm cobertura completa. No Brasil, com Aqua, são
164 meses entre 2012 e 2025.

### 3. Estratégias comparadas

| Estratégia | Como funciona | No FireSync |
|---|---|---|
| Grade comum | Agrega os dois sensores na mesma célula e no mesmo período | Usada no mapa e na análise de sensibilidade (0,1° a 1°, mês e dia) |
| **A** — Fator global | `k = Σ VIIRS / Σ MODIS` na sobreposição da região | Método `Fator global da região` |
| **B** — Fator por mês | Um fator para cada mês do ano, com encolhimento para o fator global (recomendado) | Método `Fator por mês com encolhimento` |
| **C** — Modelo de contagem | Regressão log-log: `log(1+VIIRS) = a + b·log(1+MODIS)`, com correção de retransformação (smearing) | Método `Regressão log-log` |
| **D** — Machine learning | Gradient Boosting com perda de Poisson; variáveis: MODIS, mês (seno/cosseno), fração de alta confiança, FRP médio | Método `Gradient Boosting (Poisson)` |
| Índice relativo | Percentil de cada mês dentro do próprio sensor | Usado nas anomalias, que não dependem da escala do sensor |

**Fator por mês com encolhimento (método B).** A razão VIIRS/MODIS muda com a estação: na seca predominam fogos
grandes, que o MODIS também vê; na estação chuvosa, os fogos são pequenos, e o VIIRS vê muito mais. O fator de cada
mês do ano é:

```
k_mes = (Σ VIIRS_mes + α · k_global) / (Σ MODIS_mes + α),   α = 200 detecções MODIS
```

Quando um mês tem poucas detecções MODIS, o fator fica perto do fator global. Quando tem muitas, prevalece a razão
observada naquele mês. Isso evita fatores extremos em meses com pouca atividade.

**Por que B é o recomendado.** O método B tem erro e viés próximos dos melhores, é fácil de explicar e se mantém
estável na validação temporal. A regressão log-log tem erro anual menor no Brasil, mas tem MAE e viés maiores.
O Gradient Boosting não melhora o resultado e é menos transparente.

**Casos especiais.**
- Se nenhum dos sensores detectou focos na sobreposição, o fator é 1.
- Se só o VIIRS detectou, não há como calibrar o MODIS: os meses antes de 2012 ficam “sem dados”, e o site avisa.

### 4. Série final, sem dupla contagem

```
se o VIIRS cobre ≥ 80% dos dias do mês -> VIIRS observado
senão, se o MODIS cobre                -> MODIS × fator  (com intervalo de 90%)
senão                                  -> sem dados
```

Os dois sensores **nunca são somados**. A partir de 2012, o MODIS só é usado em meses com falha de cobertura do
VIIRS.

### 5. Validação

- **Validação cruzada por ano:** cada ano da sobreposição é previsto por um modelo treinado sem aquele ano. Separar
  o ano inteiro evita vazamento de informação entre meses vizinhos.
- **Validação temporal:** treina com os anos até 2018 e testa de 2019 em diante.
- **Métricas:** MAE, RMSE, viés absoluto e percentual, correlação em escala log e erro anual mediano. O erro anual
  usa só anos com os 12 meses na sobreposição e com detecções VIIRS.
- **Bootstrap por blocos anuais:** reamostra anos inteiros 300 vezes e dá o intervalo de 90% do fator de cada mês.
- **Estabilidade do fator:** razão VIIRS/MODIS ano a ano, com tendência de Theil-Sen e teste de Kendall. Serve para
  detectar deriva de sensor.
- **Viés por nível de atividade:** viés separado por tercis de atividade, para ver se o método corrige demais em
  meses fracos ou fortes.
- **Sensibilidade à grade:** concordância espacial Aqua × S-NPP em células de 0,1° a 1° e janelas de dia e mês.

### 6. Incerteza dos meses estimados

O intervalo de 90% vem dos resíduos da validação cruzada, em escala logarítmica:
`r = log((VIIRS + 1) / (previsto + 1))`. Os quantis de 5% e 95% de `r` são aplicados a cada estimativa.

Os quantis são calculados separadamente para meses com previsão zero e com previsão positiva, porque os erros desses
dois grupos são muito diferentes. Se um grupo não tem resíduos, usa os de todos os meses. Meses observados pelo VIIRS
não têm faixa de incerteza.

### 7. Tendências

Tendência de Theil-Sen (mediana das inclinações, robusta a anos extremos) com teste de Mann-Kendall. Ambos usam só
anos com os 12 meses disponíveis.

## Resultados da validação (Brasil)

MODIS Aqua, todas as confianças, 164 meses de sobreposição. Valores em detecções mensais.

| Método | MAE | Viés % | Erro anual mediano % | Viés % no teste temporal (> 2018) |
|---|---:|---:|---:|---:|
| Sem harmonização (MODIS bruto) | 95.762 | −84,5 | 84,3 | −84,5 |
| A — Fator global | 10.140 | 0,0 | 2,6 | 0,8 |
| **B — Fator por mês (recomendado)** | **7.594** | **0,0** | **2,3** | **0,7** |
| C — Regressão log-log | 8.873 | −1,4 | 1,7 | 0,2 |
| D — Gradient Boosting | 11.743 | −1,2 | 6,2 | 1,5 |

Sem harmonização, o MODIS registra cerca de **85% menos** detecções que o VIIRS. Com o método B, o viés cai para perto
de zero e o total anual erra 2,3% na mediana. Os valores mudam conforme o recorte e os filtros; a página
**Harmonização** recalcula a tabela para o recorte escolhido.

## Assistente

O assistente **não usa modelo de linguagem**. Ele identifica a intenção da pergunta por palavras-chave e responde com
valores calculados a partir da série do recorte atual. Se não entender a pergunta, ele diz isso e mostra exemplos.
Assim, ele não inventa números.

Perguntas que ele responde:

- Qual foi o mês com maior atividade de fogo nesta região?
- Qual foi o ano com menor atividade?
- A atividade atual está acima da média histórica?
- Quais anos apresentaram maiores anomalias?
- Como a atividade de fogo mudou nos últimos dez anos?
- Qual bioma apresentou maior aumento relativo?
- Qual é a confiabilidade da comparação entre sensores?
- Qual é a estação do fogo nesta região?

## Estrutura do código

```
app.py                     interface Streamlit (páginas, filtros, gráficos)
focos/
  dados.py                 leitura de data/, séries por região ou área, cobertura
  harmonizacao.py          métodos, validação, bootstrap, incerteza, série harmonizada
  indicadores.py           anomalias, totais anuais, tendência, estação do fogo
  assistente.py            intenções e respostas do assistente
  relatorio.py             relatórios Markdown e PDF
pipeline/agregar_firms.py  CSVs brutos do FIRMS -> arquivos de data/
tests/                     testes automatizados (pytest)
.streamlit/config.toml     tema e configuração do servidor
```

## Reprocessar os dados

Só é necessário para atualizar os dados ou mudar a agregação.

1. Instale as dependências do pipeline, que incluem GeoPandas:
   ```bash
   pip install -r requirements-pipeline.txt
   ```
2. Baixe em https://firms.modaps.eosdis.nasa.gov/country/ os CSVs anuais do Brasil (`modis_<ano>_Brazil.csv` e
   `viirs-snpp_<ano>_Brazil.csv`) para uma pasta, por exemplo `~/fire_raw`.
3. Na mesma pasta, coloque `biomes_2019_simplified.parquet` e `states_2020_simplified.parquet` do geobr
   (repositório `ipea/geobr_prep_data`).
4. Rode:
   ```bash
   python pipeline/agregar_firms.py --bruto ~/fire_raw --saida data
   ```

## Testes

```bash
pip install pytest
python -m pytest -q
```

São 24 testes:

- `test_harmonizacao.py`: fator global, ausência de soma entre sensores, preferência pelo VIIRS, meses sem dados,
  redução de viés, encolhimento, bootstrap e métricas.
- `test_indicadores_assistente.py`: percentis, classes de anomalia, tendência, estação do fogo e respostas do
  assistente.
- `test_app.py`: abre todas as páginas com `streamlit.testing` e verifica se nenhuma gera erro.

## Publicação

O site está no **Streamlit Community Cloud** e é atualizado automaticamente a cada push na branch `main`. Para publicar
uma cópia: em https://share.streamlit.io, clique em **Create app**, escolha este repositório, a branch `main` e o arquivo
`app.py`.

Depois de um período sem visitas, o Streamlit põe o site para dormir. Quem abrir verá um botão para acordá-lo, e o
site volta em cerca de 1 minuto.

## Limitações

- **Deriva orbital:** Terra e Aqua mudaram de horário de passagem depois de 2020, e o algoritmo dos sensores mudou ao
  longo do tempo. Isso pode alterar a relação entre MODIS e VIIRS; a página Harmonização mostra a estabilidade do fator.
- **Nuvens, fumaça e ângulo de visada** afetam os dois sensores de forma diferente e não são modelados pixel a pixel.
- **Escala:** a harmonização é feita por região e por mês. Em células pequenas ou em janelas diárias, os sensores
  discordam muito sobre onde há fogo (veja a análise de sensibilidade).
- **Regiões com pouca atividade** têm fatores e anomalias instáveis. A interface sinaliza esses casos.
- **Filtro de confiança:** o calendário diário e o FRP médio do mapa usam todas as detecções, porque os agregados
  diários e o FRP não estão separados por confiança.
- **Área personalizada:** é aproximada pelas células de 0,25° cujo centro está dentro do círculo.
- **Não é previsão nem alerta:** o site descreve o passado.

## Fontes

- NASA FIRMS — MODIS C6.1 e VIIRS S-NPP 375 m Active Fire: https://firms.modaps.eosdis.nasa.gov/
- Giglio, L. et al. (2016). *The collection 6 MODIS active fire detection algorithm and fire products.* Remote
  Sensing of Environment, 178, 31–41.
- Schroeder, W. et al. (2014). *The New VIIRS 375 m active fire detection data product.* Remote Sensing of
  Environment, 143, 85–96.
- Limites de biomas e estados: IBGE, via geobr/Ipea — https://github.com/ipea/geobr
