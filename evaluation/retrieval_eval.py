"""
Éval de la RÉCUPÉRATION seule, sans juge LLM : hit rate@5 et MRR.

Pour chaque question du jeu NF U, on connaît le document et la page qui
contiennent la réponse (vérifiés dans les PDF). On appelle directement
retrieve_context (hybride + RRF + reranking, sans l'agent ni la reformulation)
et on regarde si un des 5 extraits renvoyés vient de cette page, et à quel rang.

Déterministe et gratuit en crédits LLM (seulement BGE-M3 + reranker, sur GPU) :
complète les métriques RAGAS, qui dépendent toutes d'un juge.

    QDRANT_COLLECTION=... RERANKER_MODEL=... python evaluation/retrieval_eval.py
"""

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from indexing_pipeline import (  # noqa: E402
    COLLECTION,
    RERANK_CANDIDATES,
    RERANKER_MODEL,
    retrieve_context,
)

DATASET = PROJECT_ROOT / "evaluation" / os.environ.get(
    "EVAL_DATASET", "question_answers_nfu.json"
)

# La collection d'origine contient aussi une copie de la NF U 42-001-2 (même
# édition, 2 pages de garde en plus) : un extrait de cette copie à la bonne
# page compte comme une bonne réponse, sinon on pénaliserait l'origine à tort.
ALIASES = {"NF U 42-001-2 - octobre 2020.pdf": ("NF U 42-001-2.pdf", -2)}


def normalize(source: str, page: int) -> tuple[str, int]:
    if source in ALIASES:
        target, offset = ALIASES[source]
        return target, page + offset
    return source, page


def main():
    questions = [q for q in json.loads(DATASET.read_text()) if "source_page" in q]
    rows = []
    for q in questions:
        _, docs = retrieve_context.func(q["question"])
        got = [normalize(d.metadata.get("source", ""), d.metadata.get("page", -1)) for d in docs]
        target = (q["source_document"], q["source_page"])
        rank = next((i + 1 for i, g in enumerate(got) if g == target), None)
        doc_rank = next((i + 1 for i, g in enumerate(got) if g[0] == target[0]), None)
        rows.append({"question": q["question"], "target": target, "retrieved": got,
                     "rank": rank, "doc_rank": doc_rank})
        print(f"{'✅' if rank else '❌'} rang {rank or '-'} | {q['question'][:70]}", flush=True)

    n = len(rows)
    summary = {
        "collection": COLLECTION,
        "reranker": RERANKER_MODEL,
        "rerank_candidates": RERANK_CANDIDATES,
        "n": n,
        "hit_rate@5_page": sum(r["rank"] is not None for r in rows) / n,
        "mrr_page": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "hit_rate@5_document": sum(r["doc_rank"] is not None for r in rows) / n,
        "mrr_document": sum(1 / r["doc_rank"] for r in rows if r["doc_rank"]) / n,
    }
    print("=====RETRIEVAL_JSON=====")
    print(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False))
    print("=====END=====")


if __name__ == "__main__":
    main()
