# Workshop de RAG: Residência em IA

Repositório para **dar fork e aprender fazendo**. Um único projeto, uma única base de conhecimento (a lanchonete **fictícia** Bigode Faminto) e sete blocos de notebooks, do "LLM sem base" até um pipeline completo de RAG com agentes.

## Como começar

Você precisa de uma chave de API do **Groq** (gratuita): crie uma conta em <https://console.groq.com> e gere a chave em <https://console.groq.com/keys>. Use `https://api.groq.com/openai/v1` como `LLM_BASE_URL` e escolha um modelo com suporte a tool calling na lista de <https://console.groq.com/docs/models>.

### Opção 1: GitHub Codespaces (sem instalar nada)

No repositório, clique em **Code → Codespaces → Create codespace on main**. O ambiente é criado com as dependências instaladas e o `.env` copiado do `.env.example`. Basta preencher as chaves (veja abaixo) e abrir os notebooks.

### Opção 2: instalação local

Precisa de Python 3.10+.

```bash
git clone https://github.com/Jp-mainieri/workshop_RAG.git
cd workshop_RAG

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # Windows: copy .env.example .env
```

Abra o `.env` e preencha:

```
LLM_API_KEY=         # chave do Groq (https://console.groq.com/keys)
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=           # modelo com suporte a tool calling
FIRECRAWL_API_KEY=   # só o instrutor, para a demonstração do bloco 06 (https://www.firecrawl.dev, chave em https://www.firecrawl.dev/app/api-keys)
```

O `.env` nunca vai para o Git. Depois, abra os notebooks no VS Code ou no Jupyter, selecione o kernel do `.venv` e execute de cima para baixo. Cada notebook deve ser executado **a partir da sua própria pasta** (o VS Code e o Jupyter já fazem isso).

Os índices do ChromaDB já vêm prontos em `data/chromadb/`, então não é preciso rodar o chunking para seguir os blocos 02 em diante. Na primeira execução, o modelo de embeddings (`all-MiniLM-L6-v2`) é baixado automaticamente.

## Roteiro

| Bloco | Pasta | O que você faz |
|---|---|---|
| 00 | `00. Introdução ao RAG` | Compara um LLM sem e com base de conhecimento e vê o básico de um agente com ferramenta |
| 01 | `01. Base de Conhecimento e Chunks` | Extrai o PDF, limpa o texto e divide em chunks (por parágrafos e por tamanho com overlap) |
| 02 | `02. Técnicas de Recuperação` | Busca semântica, lexical (BM25) e híbrida (RRF), e a comparação entre elas |
| 03 | `03. Avaliação de Recuperação` | Mede a recuperação com Precision@K, Recall@K, MRR e NDCG@K |
| 04 | `04. Geração de Respostas` | Compara prompts e provoca falhas: documentos conflitantes e prompt injection |
| 05 | `05. Desafio Integrador` | Em duplas, muda **um** componente do pipeline e compara com o baseline |
| 06 | `06. Demonstração Web` | **Demonstração do instrutor:** RAG com a internet via Firecrawl |
| 07 | `07. Agentes em Equipe` | Dois agentes com ferramentas diferentes atendem o mesmo pedido |

Os notebooks de chunking (bloco 01) geram os JSONs em `data/processed/` e as coleções em `data/chromadb/`, usados pelos blocos seguintes. Se alterar algum parâmetro, execute novamente o notebook correspondente.

## Estrutura

```
data/raw/               PDF da base de conhecimento e planilha complementar
data/processed/         chunks em JSON (parágrafos e tamanho fixo com overlap)
data/chromadb/          coleções persistidas do ChromaDB
data/documentos_extras/ documentos usados para provocar falhas no bloco 04
data/gabarito_respostas.json  perguntas e palavras-chave para checar as respostas geradas
NN. <bloco>/            notebooks e módulos .py de apoio de cada bloco
```

Há dois gabaritos, com propósitos diferentes: `03. Avaliação de Recuperação/ground_truth.json` avalia a **recuperação** (chunks relevantes com notas de 1 a 3) e `data/gabarito_respostas.json` avalia a **resposta gerada**.

## Limitações conhecidas

- Os gabaritos são pequenos (15 e 10 perguntas): servem para aprender, não para concluir qual técnica é melhor em geral.
- A checagem de `acertos` no desafio é por palavra-chave, uma heurística e não um avaliador de verdade.
- O comportamento nas falhas do bloco 04 depende do modelo usado.
- O modelo de embeddings é em inglês e a base está em português; a avaliação do bloco 03 ajuda a observar esse efeito.
- Os blocos 00, 04, 05 e 07 chamam o LLM e consomem a cota da sua chave. O bloco 05 faz cerca de 10 chamadas por execução.
- A base é fictícia e pequena (poucas páginas), então o Recall tende a ficar alto.

## Licença

Distribuído sob a licença [MIT](LICENSE).
