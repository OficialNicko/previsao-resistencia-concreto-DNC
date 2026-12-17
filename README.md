# Desafio Escola DNC — Previsão da resistência do concreto

Projeto de portfólio em construção para estimar a resistência à compressão do concreto (MPa) a partir da composição da mistura e da idade da amostra.

## Pergunta

Quão bem modelos simples de regressão estimam a resistência à compressão em amostras não vistas?

## Método

- Conferir e normalizar nomes de colunas; descartar linhas com valores ausentes/não numéricos.
- Remover qualquer categoria de resistência derivada do próprio alvo para evitar vazamento de informação.
- Separar treino e teste com semente fixa.
- Comparar regressão linear (com padronização) e Random Forest com MAE, RMSE e R².
- Mostrar previsões contra observações; erros e previsões não são recomendações de engenharia.

## Dados necessários

Coloque a base autorizada em `data/concrete.csv`. Deve conter os campos numéricos dos componentes e idade e uma coluna de resistência reconhecível como `Concrete compressive strength` ou `strength`. A base não acompanha este rascunho. Antes da publicação, registre a fonte, licença e atribuição exigida.

## Executar

Requer Python 3.10+, `pandas`, `numpy`, `matplotlib` e `scikit-learn`.

```bash
python -m pip install pandas numpy matplotlib scikit-learn
python analysis.py
```

Resultados são gravados em `outputs/`: métricas, previsões no conjunto de teste e gráfico observado versus previsto.

## Limitações

A validação atual é uma divisão aleatória única. Ela não mede estabilidade entre divisões e pode não representar novas condições de produção. A base observacional não comprova causalidade. Métricas médias escondem erros individuais e a previsão não substitui ensaios laboratoriais ou critérios normativos. Antes de interpretar coeficientes ou importância de atributos, verificar dependências entre componentes e faixas representadas.

## Status

Rascunho sem resultados calculados: a base não foi copiada para o projeto, e o ambiente desta sessão não tem Python executável para rodar a análise. O dashboard é apenas uma demonstração visual com números fictícios.


## Prévia do dashboard

![Dashboard demonstrativo](dashboard_preview.svg)

[Abrir dashboard HTML](dashboard_preview.html). Valores fictícios; aguardam análise real da base autorizada.

