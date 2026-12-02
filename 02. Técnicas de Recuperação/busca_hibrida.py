from busca_lexical import BuscaLexical
from busca_semantica import BuscaSemantica


class BuscaHibrida:
    """Combina busca semântica e lexical usando Reciprocal Rank Fusion (RRF)."""

    def __init__(self, colecao="paragrafos", k_rrf=60):
        self.colecao_escolhida = colecao
        self.k_rrf = k_rrf

        self.busca_semantica = BuscaSemantica(colecao=colecao)
        self.busca_lexical = BuscaLexical(colecao=colecao)

    def buscar(self, pergunta, top_k=5):
        """Executa as duas buscas e combina os rankings com RRF (maior = melhor)."""
        # print(f"[Busca Híbrida] Coleção: '{self.colecao_escolhida}' | Buscando top_{top_k}...")

        # Busca mais candidatos em cada técnica para dar margem à combinação dos rankings
        limite_busca = max(top_k * 2, 10)
        resultados_semanticos = self.busca_semantica.buscar(pergunta, top_k=limite_busca)
        resultados_lexicais = self.busca_lexical.buscar(pergunta, top_k=limite_busca)

        pontuacoes_rrf = {}
        itens_por_id = {}

        for lista in (resultados_semanticos, resultados_lexicais):
            for posicao, item in enumerate(lista, start=1):
                chunk_id = item["id"]
                itens_por_id[chunk_id] = item
                pontuacoes_rrf[chunk_id] = (
                    pontuacoes_rrf.get(chunk_id, 0.0) + 1.0 / (self.k_rrf + posicao)
                )

        ids_ordenados = sorted(
            pontuacoes_rrf,
            key=lambda chunk_id: pontuacoes_rrf[chunk_id],
            reverse=True,
        )[:top_k]

        resultados = []
        for chunk_id in ids_ordenados:
            item = itens_por_id[chunk_id]
            resultados.append({
                "id": chunk_id,
                "texto": item["texto"],
                "metadados": item["metadados"],
                "score": round(pontuacoes_rrf[chunk_id], 4),
            })

        # print(f"[Busca Híbrida] Resultados encontrados: {len(resultados)}")
        return resultados
