"""Apoio ao bloco de geração: chunks da base, documentos extras (falhas) e busca híbrida em memória."""
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA = Path(__file__).resolve().parent.parent / "data"
MODELO_EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"
DATAS = {
    "Base de Conhecimento - Bigode Faminto.pdf": "2026-11",
    "cardapio_antigo.md": "2024-01",
}


def tokenizar(texto):
    """Minúsculas, sem acentos, apenas palavras."""
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.findall(r"\w+", texto.lower())


def carregar_chunks_base(estrategia="paragrafos"):
    """Lê os chunks salvos no bloco 01 e acrescenta a data de cada documento aos metadados."""
    arquivos = {
        "paragrafos": "chunks_paragrafos.json",
        "tamanho_overlap": "chunks_tamanho_overlap.json",
    }
    caminho = DATA / "processed" / arquivos[estrategia]
    chunks = json.loads(caminho.read_text(encoding="utf-8"))
    for chunk in chunks:
        documento = chunk["metadados"]["documento"]
        if documento in DATAS:
            chunk["metadados"]["data"] = DATAS[documento]
    return chunks


def carregar_documento_extra(nome):
    """Divide um documento Markdown extra em chunks, um por seção (## ...)."""
    texto = (DATA / "documentos_extras" / nome).read_text(encoding="utf-8")
    secoes = [s.strip() for s in re.split(r"\n(?=## )", texto) if s.strip().startswith("## ")]

    chunks = []
    for i, secao in enumerate(secoes, start=1):
        metadados = {"documento": nome, "metodo": "secoes_markdown"}
        if nome in DATAS:
            metadados["data"] = DATAS[nome]
        chunks.append({"id": f"{Path(nome).stem}_{i:02d}", "texto": secao, "metadados": metadados})
    return chunks


class BuscaHibridaMemoria:
    """Busca híbrida (semântica + BM25 com RRF) sobre uma lista de chunks mantida em memória.

    Segue a mesma lógica de `BuscaHibrida` do bloco 02, mas permite misturar
    os chunks da base com documentos extras sem alterar o ChromaDB persistido.
    """

    def __init__(self, chunks, k_rrf=60):
        self.chunks = chunks
        self.k_rrf = k_rrf

        textos = [chunk["texto"] for chunk in chunks]
        self.modelo = SentenceTransformer(MODELO_EMBEDDING)
        self.embeddings = self.modelo.encode(textos, normalize_embeddings=True, show_progress_bar=False)
        self.bm25 = BM25Okapi([tokenizar(texto) for texto in textos])

    def buscar(self, pergunta, top_k=5):
        """Combina os rankings semântico e lexical com RRF (maior = melhor)."""
        embedding_pergunta = self.modelo.encode([pergunta], normalize_embeddings=True, show_progress_bar=False)[0]
        scores_semanticos = self.embeddings @ embedding_pergunta
        scores_lexicais = np.array(self.bm25.get_scores(tokenizar(pergunta)))

        pontuacoes = np.zeros(len(self.chunks))
        for scores in (scores_semanticos, scores_lexicais):
            for posicao, idx in enumerate(np.argsort(-scores), start=1):
                pontuacoes[idx] += 1.0 / (self.k_rrf + posicao)

        resultados = []
        for idx in np.argsort(-pontuacoes)[:top_k]:
            chunk = self.chunks[idx]
            resultados.append({
                "id": chunk["id"],
                "texto": chunk["texto"],
                "metadados": chunk["metadados"],
                "score": round(float(pontuacoes[idx]), 4),
            })
        return resultados
