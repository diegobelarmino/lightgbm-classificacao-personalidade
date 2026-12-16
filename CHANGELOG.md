# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [0.1.0] - 2026-12-16

### Adicionado

- Download/registro do dataset **Introvert, Extrovert & Ambivert
  Classification** (Kaggle `miadul`, Apache 2.0): 20.000 registros, 29 features
  numéricas 0–10 e alvo `personality_type` com 3 classes; SHA-256 documentado.
- Leitura e validação com padronização de tipos, checagem de nulos (0),
  duplicatas (0), faixa 0–10, classes válidas e resumo de contagens/taxas.
- EDA com balanceamento (Ambivert 6.573; Extrovert 6.857; Introvert 6.570),
  médias e amplitude por classe, eta², distribuições das features-chave,
  matriz de correlação e análise de redundância (108/406 pares com |r| > 0,5;
  2 com |r| > 0,7).
- `LGBMClassifier` multiclasse (`objective='multiclass'`, `num_class=3`) com
  todas as 29 features, sem padronização, decisão por argmax.
- Validação cruzada `StratifiedKFold(5)` e grade de 12 combinações
  (`num_leaves` 15/31/63 × `learning_rate` 0,05/0,10 × `min_child_samples`
  20/50; 300 árvores; `subsample=0,8`; `colsample_bytree=0,8`;
  `reg_lambda=1,0`). Melhor: `num_leaves=63`, `learning_rate=0,10`,
  `min_child_samples=50`; F1 macro CV 0,9968 ± 0,0007.
- Avaliação no holdout de 4.000 registros: acurácia 99,70%, F1 macro 0,9970,
  F1 ponderado 0,9970, log loss 0,0084, ROC-AUC macro 0,99998, PR-AUC macro
  0,99996, 12 erros (0,30%); métricas por classe e matriz de confusão.
- Baselines: prior das classes (acurácia 34,27%, F1 macro 0,1702) e regressão
  logística (acurácia 99,62%, F1 macro 0,9962, log loss 0,0087, 15 erros) —
  evidência de que o dataset sintético é quase linearmente separável e o ganho
  do LightGBM é marginal.
- Importância nativa de ganho e por permutação no teste; `party_liking` domina
  (0,4378 de ganho; 0,0304 de queda de F1 macro ao permutar), seguida do bloco
  de sociabilidade; features de ruído no fim.
- Relatório `reports/relatorio.md`, 8 figuras, `metricas.json`,
  `busca_hiperparametros.csv`, `metricas_por_classe.csv`,
  `medias_por_classe.csv`, `etas_quadrado.csv`,
  `importancias_lightgbm.csv`, `importancias_permutacao.csv`,
  `predicoes_teste.csv`, tudo gerado por código.
- CLI `personalidade resumo | treinar | relatorio | prever`, predição via JSON
  inline ou arquivo (3 exemplos em `exemplos/`), persistência
  `models/modelo.joblib` + `model_card.json`.
- 96 testes, Ruff, notebook executável, CI em Python 3.10–3.13, Dependabot,
  `README.md`, `AGENTS.md`, `data/README.md`, `docs/post-linkedin.md` e
  verificação `pip-audit` sem vulnerabilidades conhecidas.

[0.1.0]: https://github.com/diegobelarmino/lightgbm-classificacao-personalidade/releases/tag/v0.1.0
