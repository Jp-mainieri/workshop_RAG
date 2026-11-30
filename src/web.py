"""Busca na internet via Firecrawl, só para a DEMONSTRAÇÃO do bloco 5 (instrutor).

Os resultados saem no mesmo formato dos chunks, então rag.montar_contexto e
rag.responder funcionam sem mudanças.

Não testado contra a API real: confira o formato da resposta na documentação do Firecrawl.
"""
import json
import os

import requests

from .rag import DATA

URL = "https://api.firecrawl.dev/v2/search"


def buscar(consulta, limite=4, com_conteudo=True, max_chars=1500):
    chave = os.environ.get("FIRECRAWL_API_KEY")
    if not chave:
        raise RuntimeError("Defina FIRECRAWL_API_KEY (veja .env.example).")
    corpo = {"query": consulta, "limit": limite}
    if com_conteudo:
        corpo["scrapeOptions"] = {"formats": ["markdown"]}
    r = requests.post(
        URL,
        headers={"Authorization": f"Bearer {chave}", "Content-Type": "application/json"},
        json=corpo,
        timeout=90,
    )
    r.raise_for_status()
    dados = r.json().get("data", {})
    itens = dados.get("web", []) if isinstance(dados, dict) else dados
    saida = []
    for it in itens:
        texto = it.get("markdown") or it.get("description") or ""
        saida.append({
            "texto": texto[:max_chars],
            "fonte": it.get("url", ""),
            "titulo": it.get("title", ""),
            "secao": it.get("title", ""),
        })
    return saida


def salvar_cache(resultados, nome="cache_demo_web.json"):
    (DATA / nome).write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")


def carregar_cache(nome="cache_demo_web.json"):
    return json.loads((DATA / nome).read_text(encoding="utf-8"))
