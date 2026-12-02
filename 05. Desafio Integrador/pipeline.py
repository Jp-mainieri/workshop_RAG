"""Pipeline completo do desafio: recuperação, geração e avaliação com uma configuração editável."""
import json
from pathlib import Path

from busca_hibrida import BuscaHibrida
from busca_lexical import BuscaLexical
from busca_semantica import BuscaSemantica
from llm import PROMPTS, responder
from metricas import avaliar_dataset

DATA = Path(__file__).resolve().parent.parent / "data"
GROUND_TRUTH = Path(__file__).resolve().parent.parent / "03. Avaliação de Recuperação" / "ground_truth.json"

CONFIG_BASE = {
    "colecao": "paragrafos",   # "paragrafos" ou "tamanho_overlap"
    "metodo": "hibrida",       # "semantica", "lexical" ou "hibrida"
    "k": 3,                    # quantidade de chunks enviados ao LLM
    "prompt": "com_recusa",    # chave de PROMPTS ou um texto próprio
}

BUSCADORES = {
    "semantica": BuscaSemantica,
    "lexical": BuscaLexical,
    "hibrida": BuscaHibrida,
}

_cache_buscadores = {}


def carregar_gabarito_respostas():
    return json.loads((DATA / "gabarito_respostas.json").read_text(encoding="utf-8"))


def carregar_ground_truth():
    return json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))


def _configurar(config=None):
    cfg = {**CONFIG_BASE, **(config or {})}
    if cfg["metodo"] not in BUSCADORES:
        raise ValueError("metodo deve ser 'semantica', 'lexical' ou 'hibrida'")
    return cfg


def obter_buscador(colecao, metodo):
    """Cria (uma única vez) o buscador da combinação coleção + método."""
    chave = (colecao, metodo)
    if chave not in _cache_buscadores:
        _cache_buscadores[chave] = BUSCADORES[metodo](colecao=colecao)
    return _cache_buscadores[chave]


def acertou(resposta, chaves):
    """Heurística: a resposta contém alguma das palavras-chave esperadas?"""
    texto = resposta.lower()
    return any(chave.lower() in texto for chave in chaves)


def perguntar(pergunta, config=None):
    """Roda o pipeline para uma pergunta e devolve (resposta, chunks usados)."""
    cfg = _configurar(config)
    buscador = obter_buscador(cfg["colecao"], cfg["metodo"])
    chunks = buscador.buscar(pergunta, top_k=cfg["k"])
    return responder(pergunta, chunks, prompt=cfg["prompt"]), chunks


def rodar_pipeline(config=None, nome="", gerar=True):
    """Avalia a recuperação (somente coleção 'paragrafos') e, se gerar=True, as respostas."""
    cfg = _configurar(config)
    linha = {"nome": nome}
    linha.update({chave: cfg[chave] for chave in ("colecao", "metodo", "k")})
    linha["prompt"] = cfg["prompt"] if cfg["prompt"] in PROMPTS else "personalizado"

    if cfg["colecao"] == "paragrafos":
        buscador = obter_buscador(cfg["colecao"], cfg["metodo"])
        medias = avaliar_dataset(carregar_ground_truth(), buscador, k=cfg["k"])["medias"]
        linha.update({
            "P@K": medias["precision@k"],
            "R@K": medias["recall@k"],
            "MRR": medias["mrr"],
            "NDCG@K": medias["ndcg@k"],
        })
    else:
        linha.update({"P@K": None, "R@K": None, "MRR": None, "NDCG@K": None})

    if gerar:
        perguntas = carregar_gabarito_respostas()["perguntas"]
        certas = 0
        for item in perguntas:
            resposta, _ = perguntar(item["pergunta"], cfg)
            certas += acertou(resposta, item["chaves"])
        linha["acertos"] = f"{certas}/{len(perguntas)}"
    return linha
