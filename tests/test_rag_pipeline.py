import unittest
from unittest.mock import patch

from src import rag


class WordTokenizer:
    def tokenize(self, text):
        return text.split()

    def convert_tokens_to_ids(self, tokens):
        return tokens

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(tokens)


class RagPipelineTests(unittest.TestCase):
    def test_paragraph_chunking_preserves_sections_and_token_limit(self):
        tokenizer = WordTokenizer()
        paginas = [{
            "pagina": 1,
            "texto": (
                "1. Cardápio\n\n"
                "1.1 Opções vegetarianas\n\n"
                + "ingrediente " * 12
            ),
        }]

        chunks = rag.gerar_chunks_paragrafos_pdf(
            paginas,
            tamanho_maximo=8,
            tokenizer=tokenizer,
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk["metadados"]["tokens"] <= 8 for chunk in chunks))
        self.assertTrue(all(
            chunk["metadados"]["secao"] == "1. Cardápio > 1.1 Opções vegetarianas"
            for chunk in chunks
        ))

    def test_size_chunking_applies_exact_overlap(self):
        chunks = rag.gerar_chunks_tamanho_overlap_pdf(
            [{"pagina": 1, "texto": "a b c d e f g h i j"}],
            tamanho=4,
            overlap=1,
            tokenizer=WordTokenizer(),
        )

        self.assertEqual(
            [(c["metadados"]["inicio_token"], c["metadados"]["fim_token"]) for c in chunks],
            [(0, 4), (3, 7), (6, 10)],
        )
        self.assertTrue(all(c["metadados"]["tokens"] <= 4 for c in chunks))

    def test_processed_strategies_share_model_and_effective_parameters(self):
        for estrategia, overlap in (("paragrafo", 0), ("tamanho", rag.OVERLAP_TOKENS)):
            with self.subTest(estrategia=estrategia):
                chunks = rag.construir_chunks(estrategia, overlap=overlap)
                self.assertTrue(chunks)
                self.assertTrue(all(
                    c["metadados"]["modelo_embedding"] == rag.MODELO_EMBEDDING
                    and c["metadados"]["overlap_tokens"] == overlap
                    and c["tokens"] <= rag.TAMANHO_CHUNK
                    for c in chunks
                ))

    def test_pipeline_selects_overlap_for_each_strategy(self):
        self.assertEqual(
            rag._configurar_pipeline({"estrategia": "paragrafo"})["overlap"],
            0,
        )
        self.assertEqual(
            rag._configurar_pipeline({"estrategia": "tamanho"})["overlap"],
            rag.OVERLAP_TOKENS,
        )
        with self.assertRaises(ValueError):
            rag._configurar_pipeline({"estrategia": "paragrafo", "overlap": 5})

    def test_empty_retrieval_keeps_the_rag_prompt(self):
        with patch("src.rag.chamar_llm", side_effect=lambda mensagens: mensagens):
            mensagens = rag.responder("Pergunta", [], prompt="com_recusa")

        self.assertEqual(mensagens[0]["content"], rag.PROMPTS["com_recusa"])
        self.assertIn("(nenhum trecho foi recuperado)", mensagens[1]["content"])


if __name__ == "__main__":
    unittest.main()
