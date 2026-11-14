# Regra de rotulagem de citações

Escrita antes de qualquer rotulagem. Não alterar depois de começar; mudanças exigem nova versão e reclassificação completa.

## Unidade rotulada

Cada item é um par (vaga, requisito, citação). A mesma citação pode ser relevante para um requisito e irrelevante para outro.

## Critério

Relevante: a citação, sozinha, permitiria a um recrutador dar crédito ao requisito, mesmo que parcial.

Irrelevante: qualquer outro caso.

## Casos de borda

1. Lista de habilidades: só conta se nomear a ferramenta exata. A linha "Ferramentas: Docker, Git, GitHub Actions (CI/CD), Pytest" vale para Docker, mas não para Kubernetes.
2. Menção em contexto que não usa a ferramenta (curso, interesse, lista de estudo): irrelevante.
3. Cobre só parte do requisito: relevante se der crédito parcial real.
4. Resumo profissional e frases genéricas: irrelevante, mesmo que contenham a palavra do requisito.
5. Citação duplicada com outra mais forte no mesmo requisito: relevante. Não é erro.

## Procedimento

- Rotular todos os pares distintos produzidos pelas três configurações com LLM (mimo-no-critic, mimo-self-critic, mimo-gemini-critic).
- A fila é embaralhada e não mostra a configuração de origem nem o nome da vaga como cabeçalho.
- O rotulador é o autor do projeto. O Gemini só entra como juiz depois de concordar com esses rótulos numa amostra separada.

## Medição (separada)

- Requisito sem par: erro de extração.
- Relevante fora do gabarito: lacuna do gabarito, resolvida pela rotulagem.
- Irrelevante: erro do sistema, que entra na precisão final.
