"""Busca na internet via Firecrawl, usada apenas na demonstração do instrutor.

Os resultados seguem o mesmo formato dos chunks (id, texto, metadados, score),
então `montar_contexto` e `responder` funcionam sem alterações.
"""
import json
import os
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parent.parent / "data"
URL = "https://api.firecrawl.dev/v2/search"
CACHE = DATA / "cache_demo_web.json"


def buscar(consulta, limite=4, max_chars=1500):
    """Pesquisa na web e devolve os resultados no formato de chunks."""
    chave = os.environ.get("FIRECRAWL_API_KEY")
    if not chave:
        raise RuntimeError("Defina FIRECRAWL_API_KEY (veja .env.example).")

    resposta = requests.post(
        URL,
        headers={"Authorization": f"Bearer {chave}", "Content-Type": "application/json"},
        json={"query": consulta, "limit": limite, "scrapeOptions": {"formats": ["markdown"]}},
        timeout=90,
    )
    resposta.raise_for_status()

    dados = resposta.json().get("data", {})
    itens = dados.get("web", []) if isinstance(dados, dict) else dados

    resultados = []
    for i, item in enumerate(itens, start=1):
        texto = item.get("markdown") or item.get("description") or ""
        resultados.append({
            "id": f"web_{i:02d}",
            "texto": texto[:max_chars],
            "metadados": {"documento": item.get("url", ""), "titulo": item.get("title", "")},
            "score": None,
        })
    return resultados


def salvar_cache(resultados):
    CACHE.write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")


def carregar_cache():
    """Lê o cache salvo e converte o formato antigo (fonte/titulo) para o formato de chunks."""
    resultados = json.loads(CACHE.read_text(encoding="utf-8"))
    convertidos = []
    for i, item in enumerate(resultados, start=1):
        if "metadados" not in item:
            item = {
                "id": f"web_{i:02d}",
                "texto": item["texto"],
                "metadados": {"documento": item.get("fonte", ""), "titulo": item.get("titulo", "")},
                "score": None,
            }
        convertidos.append(item)
    return convertidos
