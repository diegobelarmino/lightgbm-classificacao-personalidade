# AGENTS.md

Instruções para agentes que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev,notebook]"
personalidade resumo
personalidade treinar
personalidade relatorio
personalidade prever --arquivo exemplos/perfil_extrovertido.json
pytest
ruff check .
ruff format --check .
```

## Regras

- **Nunca descartar features:** o enunciado pede as 29 preditoras
  (`PREDITORAS` em `src/personalidade/dados.py`). As features sem sinal
  (`emotional_stability`, `stress_handling`, `creativity`, `curiosity`,
  `empathy`) são documentadas via eta²/importância, não removidas.
- **É classificação multiclasse (3 classes)**, não binária nem multirrótulo:
  `CLASSES = ["Ambivert", "Extrovert", "Introvert"]` em ordem alfabética para
  alinhar `classes_` do LightGBM/scikit-learn e as colunas de probabilidade.
  A decisão é por `argmax`, não por limiar 0,5.
- **O teste é sagrado:** `validar_cruzado`, escolha de hiperparâmetros e
  features rodam só no treino/validação cruzada. O holdout 80/20 é avaliado uma
  vez; não ajustar nada no teste.
- **Sempre comparar com dois baselines:** (a) prior das classes
  (`baseline_prioritaria`); (b) `LogisticRegression` multinomial nas 29 features
  (`baseline_logistica`). A regressão logística empata tecnicamente com o
  LightGBM (99,62% vs 99,70%; 15 vs 12 erros em 4.000); o relatório deve manter
  essa leitura honesta.
- **A base é a oficial do desafio e não é modificada**
  (`data/raw/personality.csv`, SHA-256
  `14821ee0dd81abdeaf6c6abe9072392e1549fc721825c39cfc723c779ef71ed6`, licença
  Apache 2.0, Kaggle `miadul`). Não gerar dados sintéticos no fluxo principal.
- **Dataset sintético e sem validade psicológica:** as classes foram geradas
  com médias específicas por classe + ruído normal. Não escrever que o modelo
  "identifica personalidade real" nem sugerir uso para decisões sobre pessoas
  (contratação, crédito, seguros, educação etc.).
- **Métricas:** acurácia, acurácia balanceada, F1 macro/ponderado,
  precisão/revocação macro, log loss, ROC-AUC/PR-AUC one-vs-rest macro, matriz
  de confusão e métricas por classe. F1 macro é o critério de seleção.
- **Nenhum número à mão no relatório:** tudo vem de
  `src/personalidade/relatorio.py` a partir dos dados e do modelo; o relatório
  é regenerado pela CI.
- **Mudança de comportamento exige teste.** O notebook e o relatório são
  executados pela CI; mantenha ambos executáveis e formatados com Ruff (Ruff
  também verifica `.ipynb`).
- **Dependências:** antes de adicionar/atualizar pacote, verificar versão
  estável atual, changelog/breaking changes e vulnerabilidades (`pip-audit` /
  OSV). Build-system usa `setuptools>=84.1.0`; dependências atuais:
  `lightgbm>=4.7.0`, `pandas>=2.2`, `scikit-learn>=1.5`, `matplotlib>=3.9`,
  `joblib>=1.4`.

## Estrutura

```text
src/personalidade/dados.py       leitura, validação, resumo, faixas
src/personalidade/perfil.py      balanceamento, médias, eta², correlações
src/personalidade/features.py    matriz X/y e linha de predição
src/personalidade/avaliacao.py   métricas multiclasse, matriz, baseline prior
src/personalidade/modelo.py      LightGBM, CV, treino, logística, importâncias
src/personalidade/graficos.py    8 figuras Agg
src/personalidade/persistencia.py modelo.joblib + model_card.json
src/personalidade/relatorio.py   relatório e artefatos
src/personalidade/cli.py         argparse
```

## Armadilhas conhecidas

- **Ordem das classes:** `CLASSES` é alfabética (`Ambivert`, `Extrovert`,
  `Introvert`). `LogisticRegression`/`LGBMClassifier` usam `classes_`
  alfabético; `probabilidades()` reordena para `CLASSES` e `metricas()` passa
  `labels=list(classes)` ao `log_loss`. Não trocar a ordem sem reordenar as
  probabilidades.
- **Pandas 3:** `DataFrame.stack()` mantém NaN por padrão; em
  `pares_correlacionados` usamos `.dropna()` para obter 406 pares (29×28/2).
  Features constantes em `eta_quadrado` retornam 0, não NaN.
- **Baseline prior:** o argmax da prior sempre escolhe a classe majoritária
  (Extrovert, 34,28% no treino); F1 macro ~0,1702, não zero, porque a classe
  majoritária tem F1 ~0,51. Não estranhar.
- **Regressão logística:** `max_iter=3000`; com dados sintéticos quase
  separáveis, pode levar centenas de iterações. É baseline, não modelo final.
- **`LGBMClassifier`:** `verbosity=-1` para não poluir saída; `subsample` só
  funciona com `subsample_freq > 0` (usamos 1); `num_class=3` explícito.
- **Permutação:** `importancia_permutacao` usa 29 features × `n_repeats`
  previsões no teste de 4.000 linhas; com `n_repeats=5` leva poucos segundos.
- **CLI `prever`:** aceita `--arquivo` OU `--json` (mutuamente exclusivos) com
  as 29 chaves em snake_case; faltando chave gera erro 2. O modelo fica em
  `models/modelo.joblib` (joblib comprimido) + `models/model_card.json`.
- **Relatório:** `figuras=False` pula os PNGs, mas ainda grava `metricas.json`
  se `salvar_extras=True`; a CI confere 8 PNGs e todos os CSVs.
