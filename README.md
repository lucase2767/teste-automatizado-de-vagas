# Teste automatizado de vagas

Compara um currículo com uma vaga e explica o resultado com evidências: quais requisitos estão
atendidos, quais são atendidos em parte, quais faltam e o que mudar no currículo.

Ele se baseia em duas ideias que a maioria dos projetos de "converse com seu PDF" ignora:

1. **Nada chega ao usuário sem verificação.** Um modelo gerador escreve a avaliação e precisa
   citar o currículo literalmente. Um crítico confere cada citação com o texto recuperado, devolve
   os itens rejeitados para revisão, e o que continuar sem verificação depois das rodadas
   permitidas é rebaixado, não mostrado.
2. **A qualidade da recuperação é medida, não presumida.** Um conjunto de avaliação rotulado em
   PT/EN compara estratégias de divisão e recuperadores, com uma linha de base aleatória e
   intervalos de confiança ao lado de cada número.

Funciona em português e em inglês, inclusive com vaga em um idioma e currículo no outro.

## Por que este projeto existe

Eu construí isto para acelerar a minha busca por emprego. A maioria das vagas parece relevante à
primeira vista, e conferir cada uma contra as minhas habilidades à mão consome tempo que prefiro
gastar me candidatando. A ferramenta compara os requisitos da vaga com o meu currículo e mostra,
com citações do currículo, quais requisitos eu já atendo, quais atendo em parte e quais não atendo.
O objetivo é encontrar mais rápido as vagas que realmente combinam com as minhas habilidades, e
ver o que melhorar no currículo para as vagas que estou buscando.

> Status: núcleo funcional (v0.1). O pipeline, a API, a CLI, os testes e a avaliação de
> recuperação rodam offline. O caminho com LLM tem testes contra um servidor compatível com
> OpenAI com respostas roteirizadas, e já foi avaliado de ponta a ponta com modelos reais (ver
> [Avaliação de ponta a ponta](#avaliação-de-ponta-a-ponta)). Veja o [Roteiro](#roteiro).

## Como funciona

![Fluxo do sistema: extração de requisitos, divisão e índice do currículo, recuperação, gerador, crítico, aplicação e relatório](docs/images/how-it-works.png)

| Etapa | Módulo | O que faz |
|---|---|---|
| Extrair | `extract.py` | Transforma a vaga em requisitos atômicos, marcados como `must` ou `nice` |
| Dividir | `chunking.py` | Quatro estratégias; cada trecho guarda suas posições de caractere no currículo |
| Recuperar | `retrieval.py` | BM25, denso ou híbrido (fusão de rankings recíprocos) |
| Gerar | `assess.py` | Status por requisito, cada afirmação apoiada por uma citação literal |
| Crítico | `critic.py` | Checagem determinística das citações e, depois, revisão por LLM (opcionalmente outro modelo) que descarta citações não relacionadas e rejeita apoio fraco |
| Aplicar | `critic.py` | Descarta citações não verificáveis e rebaixa o status |
| Rastrear | `observability.py` | Latência, tokens e custo por chamada de LLM e por requisição |

A saída estruturada é validada com Pydantic em toda chamada ao LLM. Uma resposta inválida volta
ao modelo uma vez, junto com o erro de validação, antes de a chamada falhar.

## Início rápido

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Offline, sem modelo (linha de base por palavras-chave)
automate_job analyze --job data/samples/job_ai_engineer_pt.md --cv data/eval/cvs/cv_pt_suporte.md

# API
uvicorn automate_job.api:app --reload     # documentação em http://localhost:8000/docs
```

### Com um modelo

Qualquer endpoint compatível com OpenAI funciona. Para um modelo local com o [Ollama](https://ollama.com):

Crie um arquivo `.env` na raiz do projeto (ele é lido automaticamente):

```ini
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=<um modelo de `ollama list`>
EMBED_BASE_URL=http://localhost:11434/v1
EMBED_MODEL=bge-m3
```

```bash
ollama pull bge-m3                     # multilíngue, o que importa para o casamento PT/EN
automate_job analyze --job job.md --cv cv.pdf
curl -s localhost:8000/health          # com a API rodando: mostra o modo ativo e os modelos
```

Variáveis de ambiente reais têm prioridade sobre o arquivo. Todas as configurações estão em
[`.env.example`](.env.example).

**Crítico externo.** Por padrão, o modelo do gerador também revisa o próprio trabalho, e um modelo
pequeno tende a aprovar evidências fracas que ele mesmo produziu. Defina `CRITIC_MODEL` para que
outro modelo faça a revisão: um modelo maior no mesmo servidor Ollama, ou um modelo hospedado por
qualquer endpoint compatível com OpenAI (`CRITIC_BASE_URL`, `CRITIC_API_KEY`). O crítico só vê o
requisito e as citações, então os prompts são curtos e baratos. Com um crítico hospedado, trechos
do currículo saem da sua máquina: use-o com os dados sintéticos ou com consentimento para
currículos reais. Se o crítico falhar, a execução continua apenas com a checagem determinística
das citações e informa isso em `warnings`.

Gemini pela Google AI Studio, por exemplo:

```ini
CRITIC_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
CRITIC_API_KEY=<chave do AI Studio>
CRITIC_MODEL=<id do modelo no AI Studio>
CRITIC_TEMPERATURE=1.0     # o Google recomenda 1.0 para Gemini 3; valores menores podem entrar em loop
CRITIC_REASONING_EFFORT=low
```

O cliente lida com as diferenças comuns entre provedores: espera em limites de taxa (HTTP 429),
desativa o modo JSON se o provedor o rejeitar, e trata uma resposta vazia (um modelo de raciocínio
que esgotou os tokens) como erro, em vez de tentar interpretá-la.

**Modelos locais pequenos.** A amostragem padrão é gulosa (temperatura 0), que é reproduzível, mas
pode fazer modelos pequenos entrarem em loop até o servidor interromper a resposta. O model card do
Qwen3 recomenda não usar decodificação gulosa; para ele, adicione ao `.env`:

```ini
LLM_TEMPERATURE=0.7
LLM_TOP_P=0.8
LLM_PRESENCE_PENALTY=1.5
LLM_PROMPT_SUFFIX=/no_think
ASSESS_BATCH_SIZE=1
```

Sem `LLM_BASE_URL`, o pipeline roda no modo `heuristic`: uma linha de base léxica de cobertura por
palavras-chave, que mantém o projeto executável em qualquer lugar e dá ao pipeline com LLM um
ponto de comparação. Ela não enxerga sinônimos nem casa termos entre idiomas.

### API

```bash
curl -s localhost:8000/analyze -H 'content-type: application/json' \
  -d '{"job_text": "Requisitos:\n- Experiência com Python\n- Conhecimento em Kubernetes",
       "cv_text": "Escrevi scripts em Python e PowerShell para automatizar contas de usuário."}'

curl -s localhost:8000/analyze/upload -F job_text="$(cat job.md)" -F cv_file=@cv.pdf
curl -s localhost:8000/stats        # requisições, latência, tokens e custo desde a inicialização
```

### Docker

```bash
docker compose up --build
```

## Avaliação

```bash
python -m automate_job.evals.run          # gera reports/retrieval_eval.{md,json}
```

### Avaliação de recuperação

**Conjunto de dados.** 48 casos sobre 6 currículos (3 em PT, 3 em EN), 12 por par de idiomas
(idioma da consulta para idioma do currículo). Um caso é um requisito de vaga, um currículo e a
evidência de referência: cada trecho do currículo que um recrutador aceitaria como evidência,
guardado como texto e resolvido para intervalos de caracteres, para que os rótulos não dependam da
estratégia de divisão. Um trecho é relevante quando cobre pelo menos metade de um intervalo de
referência.

**Métricas.**

- `hit@600c`: a evidência aceita está nos primeiros 600 caracteres do texto recuperado. É a métrica
  para escolher uma configuração, porque compara divisores com o mesmo orçamento de contexto.
  `hit@k` não serve para isso: três trechos de 370 caracteres já são a maior parte de um currículo.
- `MRR` com intervalo de confiança de 95% por bootstrap, ao lado do **MRR esperado de um ranking
  aleatório**. Currículos são curtos, então o acaso pontua alto; um MRR não significa nada sem essa
  coluna.
- **Comparações pareadas.** Os sistemas ranqueiam os mesmos casos, então as diferenças são
  calculadas por bootstrap caso a caso. O relatório responde três perguntas assim: o modelo de
  embeddings supera a linha de base léxica? O título da seção ajuda? Limpar a consulta ajuda?

**Linhas de base offline** (`hashing` é um vetor de n-gramas de palavras e caracteres com hash, sem
semântica; as linhas híbridas estão no relatório completo):

| divisor | recuperador | trechos/CV | hit@600c | hit@3 | MRR [IC 95%] | MRR aleatório |
|---|---|---:|---:|---:|---|---:|
| seção (sem título) | denso (hashing) | 9,2 | 0,792 | 0,833 | 0,706 [0,61, 0,81] | 0,418 |
| marcadores (sem título) | denso (hashing) | 14,5 | 0,771 | 0,729 | 0,656 [0,55, 0,77] | 0,312 |
| seção | denso (hashing) | 9,2 | 0,750 | 0,792 | 0,737 [0,64, 0,84] | 0,418 |
| marcadores | denso (hashing) | 14,5 | 0,750 | 0,667 | 0,611 [0,50, 0,72] | 0,312 |
| frases | denso (hashing) | 5,0 | 0,646 | 0,917 | 0,770 [0,68, 0,85] | 0,584 |
| marcadores | bm25 | 14,5 | 0,604 | 0,396 | 0,348 [0,27, 0,44] | 0,312 |
| tamanho fixo | denso (hashing) | 5,3 | 0,521 | 0,896 | 0,709 [0,62, 0,80] | 0,605 |
| seção | bm25 | 9,2 | 0,479 | 0,583 | 0,461 [0,38, 0,55] | 0,418 |
| frases | bm25 | 5,0 | 0,354 | 0,729 | 0,585 [0,50, 0,68] | 0,584 |
| tamanho fixo | bm25 | 5,3 | 0,292 | 0,750 | 0,547 [0,46, 0,64] | 0,605 |

Grade completa, quebra por par de idiomas e ablações: [`reports/retrieval_eval.md`](reports/retrieval_eval.md).

**Com bge-m3** (embeddings multilíngues via Ollama, melhores linhas; grade completa no relatório):

| divisor | recuperador | trechos/CV | hit@600c | hit@3 | MRR [IC 95%] | MRR aleatório |
|---|---|---:|---:|---:|---|---:|
| marcadores | denso | 14,5 | 0,979 | 0,917 | 0,818 [0,73, 0,90] | 0,312 |
| marcadores (sem título) | denso | 14,5 | 0,938 | 0,896 | 0,811 [0,72, 0,90] | 0,312 |
| seção | denso | 9,2 | 0,896 | 0,938 | 0,793 [0,70, 0,88] | 0,418 |
| frases | denso | 5,0 | 0,667 | 0,958 | 0,795 [0,71, 0,87] | 0,584 |
| tamanho fixo | denso | 5,3 | 0,646 | 0,958 | 0,771 [0,69, 0,84] | 0,605 |
| marcadores | híbrido | 14,5 | 0,854 | 0,667 | 0,577 [0,48, 0,68] | 0,312 |

Comparações pareadas (bootstrap por caso, IC de 95%):

| pergunta | configuração | diferença em MRR | diferença em hit@600c |
|---|---|---|---|
| bge-m3 vs hashing | marcadores | +0,207 [+0,10, +0,32] | +0,229 [+0,12, +0,35] |
| bge-m3 vs hashing | seção | +0,056 [-0,06, +0,17] | +0,146 [+0,04, +0,27] |
| título vs sem título (bge-m3) | marcadores | +0,007 [-0,05, +0,07] | +0,042 [+0,00, +0,10] |
| consulta limpa vs bruta (bge-m3) | marcadores | +0,032 [-0,03, +0,10] | +0,000 [+0,00, +0,00] |
| consulta limpa vs bruta (bge-m3) | frases | +0,078 [+0,03, +0,13] | +0,104 [+0,02, +0,21] |

**O que os números dizem**

- **Padrão: trechos por marcadores, busca densa com bge-m3, 6 trechos.** A evidência está nos
  primeiros 600 caracteres em 47 de 48 casos, e o ganho sobre a linha de base léxica é o maior e
  claramente significativo (+0,207 de MRR).
- **O modelo de embeddings importa mais com trechos pequenos.** Com trechos grandes, qualquer
  método encontra a evidência devolvendo a maior parte do currículo, então os modelos deixam de se
  distinguir.
- **A busca híbrida piora em todas as configurações.** O BM25 fica no nível aleatório em consultas
  curtas no estilo de requisito, e a fusão de rankings puxa o ranking denso para baixo junto.
- **O contexto do título não tem efeito mensurável na recuperação.** Ele fica ligado porque o
  gerador vê a seção de cada trecho ("Projetos > ..."), o que importa para avaliá-lo.
- **Limpar a consulta só ajuda em trechos por frase**, então fica desligado por padrão
  (`CLEAN_QUERY`).

**O que os números offline dizem**

- **O tamanho do trecho define a métrica de orçamento.** Trechos grandes (tamanho fixo, frases)
  parecem melhores em hit@3 e piores em hit@600c: encontram a evidência devolvendo a maior parte do
  currículo.
- **O BM25 fica no nível aleatório** em trechos de tamanho fixo e por frase. Consultas curtas no
  estilo de requisito compartilham poucas palavras exatas com um marcador do currículo.
- **O contexto do título e a limpeza da consulta não têm efeito significativo** com o embedder de
  hashing (todos os intervalos pareados incluem zero).

**Limitações, ditas com clareza**

- Os currículos são sintéticos e as consultas foram escritas pelo mesmo autor dos rótulos, então
  são mais fáceis do que vagas reais. Vocabulário técnico em PT e EN compartilha muitos cognatos,
  o que infla a comparação de n-gramas de caracteres em `pt->en`.
- Os rótulos foram revisados uma vez depois da análise de erros (v2: toda evidência aceitável, em
  vez de um trecho por caso). Ainda não há um conjunto de validação separado, então as escolhas de
  configuração feitas neste conjunto são otimistas até serem confirmadas em casos novos.
- 48 casos geram intervalos largos; os números por par (12 casos) são apenas indicativos.
- Só a recuperação é avaliada aqui. O veredito de ponta a ponta está na seção seguinte.

Um teste de regressão em `tests/test_eval.py` falha no CI se o limite inferior do intervalo de MRR
da configuração padrão não estiver pelo menos 0,15 acima da linha aleatória (embedder offline).

### Avaliação de ponta a ponta

```bash
python -m automate_job.evals.e2e --cv caminho/para/cv.pdf --reps 3   # gera reports/e2e/
```

Roda o pipeline inteiro (extração de requisitos, recuperação, geração, crítico, aplicação) sobre
vagas rotuladas, para quatro configurações: `heuristic` (sem LLM), `mimo-no-critic` (o gerador, com
o crítico LLM desligado; a checagem determinística de citações continua ativa),
`mimo-self-critic` (o gerador revisa a si mesmo) e `mimo-gemini-critic` (um crítico hospedado, vindo
de `CRITIC_*`). Os modelos vêm do `.env`; o currículo é passado na linha de comando e não é guardado
no repositório.

- **Gabarito:** [`data/eval/e2e/gold.jsonl`](data/eval/e2e/gold.jsonl). 146 requisitos sobre 14
  vagas em que o autor se candidatou, cada um com um veredito (met / partial / missing) e os
  trechos do currículo que contam como evidência aceitável. Toda citação aceitável é conferida para
  aparecer literalmente no currículo. As vagas estão em [`data/eval/e2e/jobs/`](data/eval/e2e/jobs).
  As vagas J01 a J07 foram rotuladas antes de qualquer modelo rodar. As vagas J08 a J14 foram
  rotuladas depois de uma execução exploratória dos modelos sobre elas, sem gabarito, e apenas para
  conferir a distribuição dos resultados. Todos os rótulos são do autor, não revisados por outra
  pessoa.
- **Casamento:** cada requisito do gabarito é pareado com o requisito extraído de maior
  similaridade de embeddings (um a um, limiar 0,6). Um requisito do gabarito sem par conta como
  veredito errado, então erros de extração entram no número de acurácia.
- **Acurácia do veredito:** fração dos requisitos do gabarito cujo status final é igual ao veredito
  do gabarito.
- **Precisão das citações:** fração das citações na saída final que são relevantes. Uma citação é
  relevante quando contém uma citação aceitável ou está contida nela (após normalizar espaços e
  caixa). Citações de requisitos que não casaram com nenhum item do gabarito contam como não
  relevantes.
- **Latência e custo:** tempo de parede de `Matcher.analyze` e custo a partir de `CRITIC_PRICE_*` e
  `PRICE_*`. Modelos locais não geram custo aqui.
- **Repetições:** cada configuração roda `--reps` vezes. Cada métrica é um valor por repetição,
  reportada como média com intervalo t de 95% (gl = reps - 1). Com três repetições o intervalo é
  largo; a heurística é determinística, então o intervalo dela não tem largura.

A saída bruta de cada execução (incluindo citações do currículo) vai para `reports/e2e/runs.jsonl`,
que está fora do Git. `reports/e2e/e2e_eval.md` traz o resumo.

## Decisões de projeto

- **Citações literais, verificadas em código.** Pedir a um modelo que diga se a própria resposta
  está fundamentada não é confiável. Exigir uma citação exata transforma a fundamentação em uma
  comparação de strings que não pode ser contornada. O crítico LLM só é usado para o que o código
  não consegue checar: se uma citação real de fato sustenta a afirmação.
- **Falhar fechado.** Depois de `MAX_CRITIC_ROUNDS`, evidências não verificadas são removidas e o
  status é rebaixado. Uma pontuação menor é melhor do que uma fabricação com ar de certeza.
- **Posições em todo trecho.** Elas tornam a avaliação independente do divisor e tornam a evidência
  rastreável até a fonte.
- **Sem framework de agentes.** O laço tem cerca de 30 linhas em `pipeline.py`. Um framework
  adicionaria dependências sem remover complexidade real neste tamanho.
- **Índice em memória.** Um currículo são algumas dezenas de trechos. `Retriever` é a interface por
  onde entrariam pgvector ou Qdrant quando o corpus tiver muitos currículos.
- **Um único cliente HTTP para todos os provedores.** Ollama, vLLM e provedores hospedados falam o
  formato de chat da OpenAI, então não há dependência de SDK.

## Roteiro

- [ ] Conjunto de validação separado, para confirmar as escolhas feitas no conjunto de
      desenvolvimento
- [ ] Substituir ou ampliar o conjunto sintético com vagas e currículos reais, anonimizados
- [ ] Avaliação de ponta a ponta: vereditos rotulados por requisito, LLM-as-judge para as
      justificativas, comparação de 2 ou 3 modelos em acurácia, latência e custo
- [ ] Medir o crítico: taxa de citações fabricadas antes e depois do laço
- [ ] Tradução da consulta como experimento medido (a remoção de texto padrão já está na grade)
- [ ] Detecção de cabeçalhos em texto de PDF, onde não existem títulos em markdown
- [ ] Exportar traces para Langfuse ou OpenTelemetry
- [ ] Pequena interface web e publicação
- [ ] Modo em lote: ranquear muitas vagas para um currículo, com banco vetorial

## Desenvolvimento

```bash
ruff check . && ruff format --check .
pytest -q
```

```
src/automate_job/   pipeline, API, CLI
  evals/         carregador do conjunto, métricas, grade de avaliação
data/eval/       currículos sintéticos e casos rotulados de recuperação
data/samples/    exemplos de vagas
docs/images/     imagens da documentação
reports/         relatórios de avaliação gerados
tests/           testes unitários e de integração
```
