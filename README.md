# Classificação de perfis de personalidade com LightGBM

[![CI](https://github.com/diegobelarmino/lightgbm-classificacao-personalidade/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/lightgbm-classificacao-personalidade/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Resolução completa do desafio **Ensemble com LightGBM** da
[Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-ensemble-light-gbm?module_slug=desafio-light-gbm),
usando o dataset **Introvert, Extrovert & Ambivert Classification**
([Kaggle](https://www.kaggle.com/datasets/miadul/introvert-extrovert-and-ambivert-classification),
`miadul`, licença Apache 2.0): 20.000 registros, 29 features numéricas em escala
0–10 e a variável-alvo `personality_type` com três classes — **Ambivert**,
**Extrovert** e **Introvert**.

Todas as 29 features foram mantidas. O projeto inclui validação de qualidade,
EDA narrada, modelo `LGBMClassifier` multiclasse, validação cruzada 5-fold,
baselines (prior e regressão logística), avaliação por classe, importância
nativa e por permutação, relatório gerado por código, 8 figuras, notebook
executável, CLI com predição via JSON, 96 testes, CI e publicação.

📄 **Relatório completo:** [`reports/relatorio.md`](reports/relatorio.md)
💼 **Rascunho de post para o LinkedIn:** [`docs/post-linkedin.md`](docs/post-linkedin.md)

## Resultados

| Métrica | Valor |
| --- | --- |
| Base | 20.000 registros (16.000 treino / 4.000 teste), 29 features, 3 classes |
| Classes | Ambivert 6.573 (32,87%), Extrovert 6.857 (34,28%), Introvert 6.570 (32,85%) |
| Features | 29 numéricas contínuas em escala 0–10; sem nulos e sem duplicatas |
| Modelo | `LGBMClassifier` multiclass; 300 árvores; `num_leaves=63`; `learning_rate=0,10`; `min_child_samples=50`; `subsample=0,8`; `colsample_bytree=0,8`; `reg_lambda=1,0` |
| F1 macro (validação cruzada 5-fold) | **0,9968 ± 0,0007** |
| Acurácia / acurácia balanceada (teste) | **99,70%** / 99,70% |
| F1 macro / F1 ponderado (teste) | **0,9970** / 0,9970 |
| Precisão / revocação macro (teste) | 99,70% / 99,70% |
| Log loss (teste) | **0,0084** |
| ROC-AUC macro / PR-AUC macro (teste) | **0,99998** / 0,99996 |
| Erros no teste | **12 de 4.000 (0,30%)** |
| Baseline: prior das classes | acurácia 34,27%; F1 macro 0,1702 |
| Baseline: regressão logística | acurácia 99,62%; F1 macro 0,9962; log loss 0,0087; 15 erros |

Por classe no teste:

| Classe | Suporte | Precisão | Revocação | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ambivertido | 1.315 | 99,24% | 99,85% | 0,9955 | 0,99996 |
| Extrovertido | 1.371 | 99,93% | 99,64% | 0,9978 | 0,99999 |
| Introvertido | 1.314 | 99,92% | 99,62% | 0,9977 | 0,99998 |

### O achado que muda a leitura

O dataset é **sintético**: as 20.000 linhas foram geradas em Python/NumPy com
médias específicas por classe e ruído normal. As três classes são quase
linearmente separáveis. Uma simples **regressão logística** já atinge **99,62%
de acurácia e F1 macro 0,9962**; o LightGBM atinge **99,70% e 0,9970** — a
diferença é de apenas **3 erros em 4.000 registros** (12 contra 15). O ganho do
ensemble é marginal e este dataset não exige árvores para ser resolvido.

O sinal está concentrado em poucas features: `party_liking` (eta² 0,7428),
`alone_time_preference` (0,6624), `public_speaking_comfort` (0,6619),
`talkativeness` (0,6604), `excitement_seeking` (0,6571) e `social_energy`
(0,6513). No outro extremo, `emotional_stability` (0,0002), `stress_handling`
(0,0001) e `creativity` (0,0000) são ruído puro. Além disso, 108 dos 406 pares de
features têm |r| > 0,5 e 2 têm |r| > 0,7 (máxima 0,706 entre `party_liking` e
`public_speaking_comfort`), então boa parte das 29 colunas é redundante.

**Leitura crítica:** acurácia de 99,7% aqui mede a separação artificial de
nuvens gaussianas, não a capacidade de reconhecer personalidade humana. O
target não é um instrumento psicométrico válido e o modelo não deve ser usado
para decisões sobre pessoas reais (contratação, crédito, seguros, educação
etc.). O valor do projeto está no pipeline completo e na análise honesta.

## O que foi feito

- **Dados e qualidade:** leitura sem alterar o CSV, validação de tipos, faixas
  0–10 e classes; checagem de nulos e duplicatas (zero); todas as 29 features
  preservadas.
- **Análise exploratória:** balanceamento das classes, médias por classe,
  amplitude, eta² (variância explicada pela classe), distribuições das features
  mais discriminativas, correlações entre features e blocos de redundância.
- **Modelo:** `LGBMClassifier` com `objective='multiclass'` e `num_class=3`,
  sem padronização ou codificação (features numéricas); decisão por argmax das
  probabilidades softmax.
- **Validação:** split estratificado 80/20 (`random_state=42`);
  `StratifiedKFold(5)` no treino; grade com 12 combinações (`num_leaves` 15/31/63
  × `learning_rate` 0,05/0,10 × `min_child_samples` 20/50), 300 árvores,
  otimizando F1 macro e desempatando por log loss.
- **Baselines:** (a) prever a distribuição prévia das classes; (b)
  `LogisticRegression` multinomial nas mesmas 29 features.
- **Avaliação:** acurácia, acurácia balanceada, F1 macro/ponderado,
  precisão/revocação macro, log loss, ROC-AUC/PR-AUC one-vs-rest macro, matriz
  de confusão e TP/FP/FN/TN, precisão, revocação, especificidade, F1, ROC-AUC e
  PR-AUC por classe.
- **Interpretabilidade:** importância de ganho nativa do LightGBM e importância
  por permutação no teste (queda de F1 macro ao embaralhar cada feature),
  mostrando a concentração em `party_liking` e no bloco de sociabilidade.
- **Relatório e reprodutibilidade:** `reports/relatorio.md`, 8 figuras,
  `metricas.json`, CSVs de busca/médias/eta²/métricas por classe/importâncias/
  predições, notebook executável, CLI `personalidade resumo|treinar|relatorio|prever`,
  persistência `modelo.joblib` + `model_card.json`, 96 testes, Ruff e CI em
  Python 3.10–3.13.

## Como rodar

Requer Python 3.10+.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

pip install -e ".[dev,notebook]"

personalidade resumo
personalidade treinar
personalidade relatorio
pytest
ruff check .
ruff format --check .
```

Exemplos de predição (requer `personalidade treinar` antes):

```bash
personalidade prever --arquivo exemplos/perfil_extrovertido.json
personalidade prever --arquivo exemplos/perfil_introvertido.json
personalidade prever --arquivo exemplos/perfil_ambivertido.json
```

Também é possível passar um JSON inline com as 29 features:

```bash
personalidade prever --json '{"party_liking": 8.0, "alone_time_preference": 2.5, "talkativeness": 8.0, ...}'
```

Executar o notebook do zero:

```bash
jupyter nbconvert --to notebook --execute notebooks/desafio.ipynb \
  --output notebooks/desafio-executado.ipynb --ExecutePreprocessor.timeout=900
```

`personalidade relatorio` e `personalidade treinar` rodam a busca de 12
combinações em 5 folds (60 ajustes de 300 árvores); em CPU leva cerca de um
minuto.

## Estrutura

```text
lightgbm-classificacao-personalidade/
├── .github/
│   ├── workflows/ci.yml         lint, testes, notebook e geração do relatório
│   └── dependabot.yml
├── data/
│   ├── raw/personality.csv      dataset do Kaggle (não modificado)
│   └── README.md                fonte, licença Apache 2.0 e hash
├── docs/
│   └── post-linkedin.md         rascunho de post compartilhando o aprendizado
├── exemplos/
│   ├── perfil_ambivertido.json
│   ├── perfil_extrovertido.json
│   └── perfil_introvertido.json
├── notebooks/
│   └── desafio.ipynb            passo a passo executado pela CI
├── reports/
│   ├── relatorio.md             relatório completo gerado por código
│   ├── metricas.json            métricas, baselines, configuração e matriz
│   ├── busca_hiperparametros.csv
│   ├── metricas_por_classe.csv
│   ├── medias_por_classe.csv
│   ├── etas_quadrado.csv
│   ├── importancias_lightgbm.csv
│   ├── importancias_permutacao.csv
│   ├── predicoes_teste.csv
│   └── figuras/                 8 PNGs
├── src/personalidade/
│   ├── dados.py                 leitura, validação, resumo e faixas
│   ├── perfil.py                balanceamento, médias, eta², correlações
│   ├── features.py              matriz X/y e linha de predição
│   ├── avaliacao.py             métricas multiclasse, matriz e baseline prior
│   ├── modelo.py                LightGBM, CV, treino, logística e importâncias
│   ├── graficos.py              8 figuras (backend Agg)
│   ├── persistencia.py          modelo.joblib + model_card.json
│   ├── relatorio.py             relatório Markdown e artefatos
│   └── cli.py                   personalidade resumo|treinar|relatorio|prever
├── tests/                       96 testes
├── AGENTS.md
├── CHANGELOG.md
├── LICENSE
├── pyproject.toml
└── README.md
```

## Decisões de método

- **Todas as 29 features permanecem:** requisito do enunciado. As features sem
  sinal são expostas via eta²/importância, não removidas silenciosamente.
- **`LGBMClassifier` multiclasse:** `objective='multiclass'` e `num_class=3`
  com softmax e argmax; as classes são alfabéticas (`Ambivert`, `Extrovert`,
  `Introvert`) para alinhar `classes_` e colunas de probabilidade.
- **Sem padronização:** todas as features já estão na mesma escala 0–10 e
  árvores comparam pontos de corte; padronizar não mudaria os splits.
- **F1 macro como métrica de seleção:** dá peso igual às três classes e é
  robusto a pequenas diferenças de prevalência; log loss desempata.
- **Estratificação:** split 80/20 e 5 folds estratificados por
  `personality_type`.
- **Baselines obrigatórios:** prior e regressão logística; sem eles, 99,7%
  pareceria um ótimo resultado de ensemble, quando na verdade um modelo linear
  praticamente empata.
- **Sem SMOTE/pesos:** as classes já são equilibradas (32,9%–34,3%).
- **Importância por permutação:** evita o viés da importância de ganho em
  features correlacionadas; mede a queda real de F1 macro no teste.
- **Dependências seguras/atuais:** LightGBM 4.7.0, pandas 3.1.2, scikit-learn
  1.9.1, matplotlib 3.11.2, `setuptools>=84.1.0`; `pip-audit` sem
  vulnerabilidades conhecidas.

## Limitações

- Dataset sintético com médias específicas por classe e ruído normal: alta
  acurácia reflete separação artificial, não personalidade real.
- Sem validade psicológica: `personality_type` não é diagnóstico nem teste
  psicométrico; os rótulos das features são descritivos.
- Quase linearmente separável: a regressão logística empata tecnicamente com o
  LightGBM; um modelo mais simples seria preferível em custo e manutenção.
- Features redundantes (108 pares com |r| > 0,5) e features sem sinal
  (`emotional_stability`, `stress_handling`, `creativity`, `curiosity`,
  `empathy`).
- Avaliação única em 4.000 registros, sem validação temporal/externa nem
  intervalos de confiança; 12 erros não sustentam comparações finas.
- Balanceamento e ausência de nulos/outliers idealizados; probabilidades não
  calibradas (log loss baixo por saturação artificial).
- Ética: inferir personalidade de pessoas pode gerar discriminação; este
  projeto é apenas um exercício técnico com dados sintéticos e não deve ser
  usado para decidir sobre indivíduos.

## Licença

Código sob licença MIT — veja [`LICENSE`](LICENSE). Dataset original sob
licença Apache 2.0 (ver [`data/README.md`](data/README.md)).
