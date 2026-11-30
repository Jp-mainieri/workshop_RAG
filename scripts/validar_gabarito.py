"""Checa o gabarito SEM precisar de embeddings nem de LLM.

Uso (na raiz do repositório):  python scripts/validar_gabarito.py
Falha se algum trecho não existir no documento ou se alguma pergunta ficar sem chunk relevante.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import rag  # noqa: E402


def main():
    gab = rag.carregar_gabarito()
    doc = rag.carregar_documento(gab["documento"])
    chunks = rag.construir_chunks("paragrafo")
    erros = 0
    for q in gab["perguntas"]:
        try:
            spans = rag.localizar_trechos(doc, q["trechos"])
        except ValueError as e:
            print("ERRO", q["id"], e)
            erros += 1
            continue
        if not q.get("chaves"):
            print("ERRO", q["id"], "sem palavras-chave")
            erros += 1
        n = sum(1 for c in chunks if rag._relevante(c, spans, gab["documento"]))
        if n == 0:
            print("ERRO", q["id"], "nenhum chunk relevante")
            erros += 1
        else:
            print("ok", q["id"], f"({n} chunk(s) relevante(s))")
    print(f"{len(chunks)} chunks por parágrafo; {erros} erro(s).")
    sys.exit(1 if erros else 0)


if __name__ == "__main__":
    main()
