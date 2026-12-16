# Dataset

`raw/personality.csv` é o **Introvert, Extrovert & Ambivert Classification**
(Synthetic Personality Traits Dataset), do Kaggle, publicado por **Arif Miah**
(`miadul`) sob licença **Apache 2.0**:

- Fonte: https://www.kaggle.com/datasets/miadul/introvert-extrovert-and-ambivert-classification
- Versão: 1 (2025-06-22)
- SHA-256 do arquivo versionado: `14821ee0dd81abdeaf6c6abe9072392e1549fc721825c39cfc723c779ef71ed6`
- 20.000 registros e 30 colunas: 29 features numéricas (escala 0 a 10) e 1 alvo
  categórico `personality_type` com três classes.
- Distribuição das classes: Extrovert 6.857 (34,29%), Ambivert 6.573 (32,87%),
  Introvert 6.570 (32,85%).
- Sem valores ausentes e sem duplicatas.

O dataset é **sintético**: foi gerado em Python/NumPy com médias específicas
por classe e ruído normal. Não representa pessoas reais nem um instrumento
psicométrico válido. O arquivo original não é modificado pelo projeto; toda
validação e modelagem acontece em memória no pacote `personalidade`.
