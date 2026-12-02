"""Checa o gabarito e os dois conjuntos de chunks sem usar LLM.

Uso (na raiz do repositório):  python scripts/validar_gabarito.py
Falha se algum trecho não existir no documento ou se algum artefato não tiver chunk relevante.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import rag  # noqa: E402


def main():
    gab = rag.carregar_gabarito()
    doc = rag.carregar_documento(gab["documento"])
    erros = 0
    for q in gab["perguntas"]:
        try:
            rag.localizar_trechos(doc, q["trechos"])
        except ValueError as e:
            print("ERRO", q["id"], e)
            erros += 1
            continue
        if not q.get("chaves"):
            print("ERRO", q["id"], "sem palavras-chave")
            erros += 1
    for estrategia, overlap in (("paragrafo", 0), ("tamanho", rag.OVERLAP_TOKENS)):
        chunks = rag.construir_chunks(estrategia, overlap=overlap)
        limite = rag.TAMANHO_CHUNK
        for chunk in chunks:
            if chunk["tokens"] > limite:
                print("ERRO", chunk["id"], f"excede o limite de {limite} tokens")
                erros += 1
        sem_cobertura = []
        for pergunta in gab["perguntas"]:
            n = sum(
                1 for chunk in chunks
                if rag._relevante(chunk, pergunta["trechos"], gab["documento"])
            )
            if n == 0:
                sem_cobertura.append(pergunta["id"])
        if sem_cobertura:
            print("ERRO", estrategia, "sem chunks relevantes:", ", ".join(sem_cobertura))
            erros += len(sem_cobertura)
        else:
            print(f"ok {estrategia}: {len(chunks)} chunks; {len(gab['perguntas'])} perguntas cobertas")
    print(f"{erros} erro(s).")
    sys.exit(1 if erros else 0)


if __name__ == "__main__":
    main()
