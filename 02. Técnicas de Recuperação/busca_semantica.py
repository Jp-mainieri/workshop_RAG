from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

BASE_CHROMA = Path(__file__).resolve().parent.parent / "data" / "chromadb"

COLECOES = {
    "paragrafos": ("paragrafos", "chunks_paragrafos"),
    "tamanho_overlap": ("tamanho_overlap", "chunks_tamanho_overlap"),
}


class BuscaSemantica:
    """Realiza buscas por similaridade vetorial no ChromaDB."""

    def __init__(self, colecao="paragrafos"):
        if colecao not in COLECOES:
            raise ValueError(
                f"Coleção inválida: '{colecao}'. Use 'paragrafos' ou 'tamanho_overlap'."
            )

        pasta, nome_colecao = COLECOES[colecao]
        self.colecao_escolhida = colecao

        client = chromadb.PersistentClient(path=str(BASE_CHROMA / pasta))
        self.colecao = client.get_collection(name=nome_colecao)
        self.modelo = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def buscar(self, pergunta, top_k=5):
        """Retorna os chunks mais próximos da pergunta usando distância vetorial L2."""
        # print(f"[Busca Semântica] Coleção: '{self.colecao_escolhida}' | Buscando top_{top_k}...")

        embedding_pergunta = self.modelo.encode([pergunta]).tolist()
        total_registros = self.colecao.count()

        resposta = self.colecao.query(
            query_embeddings=embedding_pergunta,
            n_results=min(top_k, total_registros),
            include=["documents", "metadatas", "distances"],
        )

        resultados = []
        ids = resposta["ids"][0]
        documentos = resposta["documents"][0]
        metadados = resposta["metadatas"][0]
        distancias = resposta["distances"][0]

        for chunk_id, texto, meta, distancia in zip(ids, documentos, metadados, distancias):
            resultados.append({
                "id": chunk_id,
                "texto": texto,
                "metadados": meta,
                "score": round(float(distancia), 4),
            })

        # print(f"[Busca Semântica] Resultados encontrados: {len(resultados)}")
        return resultados
