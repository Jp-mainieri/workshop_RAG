# Workshop de RAG: Residência em IA

Repositório para **dar fork e aprender fazendo**. Um único projeto, uma única base de conhecimento (a lanchonete **fictícia** Bigode Faminto), 5 notebooks principais e uma demo do instrutor.

> **Status:** implementação e artefatos de chunking validados no ambiente virtual do projeto; a integração Firecrawl da demonstração também foi testada. Ainda falta validar os notebooks com LLM em um Colab limpo e com as credenciais configuradas.

## Como usar

1. Faça **fork** deste repositório.
2. No seu fork, troque `Jp-mainieri/workshop_RAG` pelo seu `usuario/repositorio` na variável `REPO` (primeira célula de cada notebook) e nos links do Colab abaixo.
3. Abra no Colab e configure as chaves em **Secrets** (ícone de chave): `LLM_API_KEY`, `LLM_MODEL` e, se precisar, `LLM_BASE_URL`. Qualquer API compatível com OpenAI serve.
4. Rodando local: crie um ambiente virtual com `python3 -m venv .venv`, ative-o (`source .venv/bin/activate` no macOS/Linux) e rode `python -m pip install -r requirements.txt`. Copie `.env.example` para `.env` e preencha. **Nunca** coloque chaves no repositório.

## Notebooks

| Notebook | Blocos | Abrir |
|---|---|---|
| `00_chunking_paragrafos` | Preparação: chunking por parágrafos com limite de tokens | [Colab](https://colab.research.google.com/github/Jp-mainieri/workshop_RAG/blob/main/notebooks/00_chunking_paragrafos.ipynb) |
| `00_chunking_tamanho_fixo_overlap` | Preparação: chunking por tamanho fixo com overlap | [Colab](https://colab.research.google.com/github/Jp-mainieri/workshop_RAG/blob/main/notebooks/00_chunking_tamanho_fixo_overlap.ipynb) |
| `01_base_e_rag` | Bloco 00: RAG sem e com base; introdução a agentes com ferramentas | [Colab](https://colab.research.google.com/github/Jp-mainieri/workshop_RAG/blob/main/notebooks/01_base_e_rag.ipynb) |
| `02_recuperacao_e_avaliacao` | 02 e 03: semântica, BM25, híbrida; P@K, R@K, MRR, NDCG | [Colab](https://colab.research.google.com/github/Jp-mainieri/workshop_RAG/blob/main/notebooks/02_recuperacao_e_avaliacao.ipynb) |
| `03_geracao_e_falhas` | 04 e 06: prompts, recusa, documentos conflitantes, prompt injection | [Colab](https://colab.research.google.com/github/Jp-mainieri/workshop_RAG/blob/main/notebooks/03_geracao_e_falhas.ipynb) |
| `04_desafio` | 07: desafio integrador em duplas | [Colab](https://colab.research.google.com/github/Jp-mainieri/workshop_RAG/blob/main/notebooks/04_desafio.ipynb) |
| `05_demo_web_firecrawl` | 05: **demonstração do instrutor** (não precisa para os participantes) | só instrutor |
| `06_agentes_em_equipe` | Agentes: comunicação entre pesquisador e revisor | [Colab](https://colab.research.google.com/github/Jp-mainieri/workshop_RAG/blob/main/notebooks/06_agentes_em_equipe.ipynb) |

Os notebooks de chunking usam as funções de extração, limpeza e divisão de `src/rag.py`; ambos usam o tokenizer e o modelo multilíngue da busca. Eles salvam os JSONs canônicos em `data/processed/`, consumidos pelos demais notebooks. O Chroma é uma demonstração de persistência com vetores normalizados e distância cosseno; a recuperação e avaliação do workshop constroem seus índices em memória. O limite padrão é 120 tokens (o modelo aceita 128, incluindo tokens especiais); chunking por parágrafos não usa overlap, e o chunking por tamanho usa 30 tokens. Se alterar os parâmetros, execute novamente o notebook correspondente e informe os mesmos valores no experimento.

## Estrutura

```
data/        bases e gabarito; `raw/` contém o PDF e a planilha complementar, `processed/` os chunks do pipeline e `chromadb/` os exemplos de índices persistentes
src/rag.py   chunking, embeddings, busca semântica/BM25/híbrida (RRF), métricas, prompts, pipeline
src/web.py   busca na web via Firecrawl (só demo do bloco 5)
scripts/     validar_gabarito.py (não precisa de LLM nem de embeddings)
```

As funções ficam em `src/rag.py` para os notebooks serem curtos; leia o arquivo depois: cada função é pequena de propósito. A base em Markdown foi extraída do PDF fictício fornecido para o workshop, mantendo os títulos e parágrafos para facilitar chunking e busca.

## Checklist do instrutor (antes de terça)

- [ ] `python scripts/validar_gabarito.py` passa (deve confirmar as 10 perguntas cobertas pelas duas estratégias).
- [ ] Rodar os dois notebooks de chunking e confirmar os arquivos em `data/processed/` e `data/chromadb/`.
- [ ] Rodar os 5 notebooks principais, do início ao fim, em um **Colab novo** (sem nada instalado) e anotar o tempo de cada um.
- [ ] Decidir como os participantes terão LLM: chave própria, chave compartilhada **com limite de gasto**, ou modelo local. Não publique chave em lugar nenhum.
- [x] Rodar `05_demo_web_firecrawl` com internet e gerar `data/cache_demo_web.json` (plano B se a rede falhar). O cache é local, não vai para o Git, e precisa estar disponível no ambiente da demonstração.
- [x] Conferir o formato de resposta da API do Firecrawl em `src/web.py`; a integração foi testada com a API real.
- [ ] Rodar `pip freeze` no Colab que funcionou e travar as versões em `requirements.txt`.
- [ ] Baixar o modelo de embeddings uma vez antes (o download em sala, com muita gente, costuma travar).
- [ ] Criar uma tag (por exemplo `workshop-terca`) e não mudar mais nada depois dela.

## Limitações conhecidas

- O gabarito tem 10 perguntas: serve para aprender, não para concluir qual técnica é melhor em geral.
- A checagem de acertos do notebook 04 é por palavra-chave (heurística), não um avaliador de verdade.
- O comportamento nas falhas do notebook 03 depende do modelo usado.
- A base é pequena (11 seções); o Recall tende a ficar alto por isso.
