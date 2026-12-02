import math

def _extrair_ids(resultados):
    """Extrai a lista de IDs a partir dos dicionários retornados pelos buscadores."""
    return [item["id"] if isinstance(item, dict) else item for item in resultados]


def precision_at_k(resultados, relevantes, k):
    """
    Calcula a proporção de chunks relevantes entre os K primeiros resultados.

    Usa K como denominador mesmo quando a busca retorna menos de K itens,
    penalizando buscas incompletas. Para gabarito vazio, retorna 0.0.
    """
    if k <= 0:
        return 0.0

    top_k_ids = _extrair_ids(resultados)[:k]
    acertos = sum(1 for chunk_id in top_k_ids if relevantes.get(chunk_id, 0) > 0)
    return acertos / k


def recall_at_k(resultados, relevantes, k):
    """
    Calcula a proporção dos chunks relevantes do gabarito recuperados no top K.

    Retorna None quando não há chunks relevantes no gabarito (não se aplica),
    evitando divisão por zero e distorção da média do dataset.
    """
    if not relevantes:
        return None

    top_k_ids = _extrair_ids(resultados)[:k]
    acertos = sum(1 for chunk_id in top_k_ids if relevantes.get(chunk_id, 0) > 0)
    return acertos / len(relevantes)


def mrr(resultados, relevantes):
    """
    Calcula o Reciprocal Rank: 1 / posição do primeiro chunk relevante.

    Retorna 0.0 quando nenhum chunk relevante aparece no ranking.
    """
    if not relevantes:
        return 0.0

    for posicao, chunk_id in enumerate(_extrair_ids(resultados), start=1):
        if relevantes.get(chunk_id, 0) > 0:
            return 1.0 / posicao

    return 0.0


def ndcg_at_k(resultados, relevantes, k):
    """
    Calcula o NDCG@K usando ganho graduado (2^rel - 1) e desconto log2(pos + 1).

    Retorna None quando não há relevâncias no gabarito (IDCG = 0).
    """
    if not relevantes or k <= 0:
        return None

    top_k_ids = _extrair_ids(resultados)[:k]

    dcg = 0.0
    for posicao, chunk_id in enumerate(top_k_ids, start=1):
        rel = relevantes.get(chunk_id, 0)
        if rel > 0:
            dcg += (2 ** rel - 1) / math.log2(posicao + 1)

    relevancias_ideais = sorted(relevantes.values(), reverse=True)[:k]
    idcg = sum(
        (2 ** rel - 1) / math.log2(posicao + 1)
        for posicao, rel in enumerate(relevancias_ideais, start=1)
        if rel > 0
    )

    if idcg == 0:
        return None

    return dcg / idcg


def avaliar_recuperacao(resultados, relevantes, k):
    """Calcula as quatro métricas para uma única pergunta no corte K."""
    p = precision_at_k(resultados, relevantes, k)
    r = recall_at_k(resultados, relevantes, k)
    m = mrr(resultados[:k], relevantes)
    n = ndcg_at_k(resultados, relevantes, k)

    return {
        "precision@k": round(p, 4),
        "recall@k": round(r, 4) if r is not None else None,
        "mrr": round(m, 4),
        "ndcg@k": round(n, 4) if n is not None else None,
    }


def avaliar_dataset(dataset, buscador, k):
    """
    Executa o buscador em todas as perguntas do gabarito e agrega as métricas.

    Métricas com valor None (casos sem chunks relevantes no gabarito) são
    desconsideradas no cálculo da média para não distorcer os resultados.
    """
    perguntas = dataset["perguntas"] if isinstance(dataset, dict) else dataset
    nome_tecnica = buscador.__class__.__name__

    # print(f"[Avaliação] Técnica: {nome_tecnica} | Perguntas: {len(perguntas)} | K={k}")

    resultados_individuais = []

    for indice, item in enumerate(perguntas, start=1):
        # print(f"  ({indice}/{len(perguntas)}) {item['id']}: {item['pergunta']}")

        recuperados = buscador.buscar(item["pergunta"], top_k=k)
        metricas = avaliar_recuperacao(recuperados, item["relevantes"], k)

        resultados_individuais.append({
            "id": item["id"],
            "pergunta": item["pergunta"],
            "relevantes": item["relevantes"],
            "recuperados": recuperados,
            "metricas": metricas,
        })

    nomes_metricas = ("precision@k", "recall@k", "mrr", "ndcg@k")
    medias = {}

    for nome in nomes_metricas:
        valores_validos = [
            registro["metricas"][nome]
            for registro in resultados_individuais
            if registro["metricas"][nome] is not None
        ]
        medias[nome] = round(sum(valores_validos) / len(valores_validos), 4) if valores_validos else 0.0

    # print(f"[Avaliação] Concluída ({nome_tecnica}, K={k}) | Médias: {medias}")

    return {
        "tecnica": nome_tecnica,
        "k": k,
        "medias": medias,
        "resultados_individuais": resultados_individuais,
    }
