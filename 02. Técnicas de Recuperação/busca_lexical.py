import re
import unicodedata
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

BASE_CHROMA = Path(__file__).resolve().parent.parent / "data" / "chromadb"

COLECOES = {
    "paragrafos": ("paragrafos", "chunks_paragrafos"),
    "tamanho_overlap": ("tamanho_overlap", "chunks_tamanho_overlap"),
}


class BuscaLexical:
    """Realiza buscas lexicais usando BM25 sobre os chunks armazenados no ChromaDB."""

    def __init__(self, colecao="paragrafos"):
        if colecao not in COLECOES:
            raise ValueError(
                f"Coleção inválida: '{colecao}'. Use 'paragrafos' ou 'tamanho_overlap'."
            )

        pasta, nome_colecao = COLECOES[colecao]
        self.colecao_escolhida = colecao

        client = chromadb.PersistentClient(path=str(BASE_CHROMA / pasta))
        self.colecao = client.get_collection(name=nome_colecao)

        # Recupera todos os chunks salvos para construir o índice BM25
        dados = self.colecao.get(include=["documents", "metadatas"])
        self.ids = dados["ids"]
        self.documentos = dados["documents"]
        self.metadados = dados["metadatas"]

        corpus_tokenizado = [self._tokenizar(texto) for texto in self.documentos]
        self.bm25 = BM25Okapi(corpus_tokenizado)

    def _tokenizar(self, texto):
        """Normaliza o texto (minúsculas, sem acentos) e extrai os termos."""
        texto = unicodedata.normalize("NFKD", texto)
        texto = "".join(c for c in texto if not unicodedata.combining(c))
        return re.findall(r"\w+", texto.lower())

    def buscar(self, pergunta, top_k=5):
        """Retorna os chunks mais relevantes segundo a pontuação BM25 (maior = melhor)."""
        # print(f"[Busca Lexical] Coleção: '{self.colecao_escolhida}' | Buscando top_{top_k}...")

        tokens_pergunta = self._tokenizar(pergunta)
        scores = self.bm25.get_scores(tokens_pergunta)

        indices_ordenados = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        resultados = []
        for idx in indices_ordenados:
            resultados.append({
                "id": self.ids[idx],
                "texto": self.documentos[idx],
                "metadados": self.metadados[idx],
                "score": round(float(scores[idx]), 4),
            })

        # print(f"[Busca Lexical] Resultados encontrados: {len(resultados)}")
        return resultados
