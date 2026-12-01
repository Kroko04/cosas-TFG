import json
import os
from dotenv import load_dotenv
from db.connection import get_connection
from rag.embeddings import embed_text

load_dotenv()

DEFAULT_TOP_K = int(os.getenv("TOP_K", "4"))
DEFAULT_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.5"))


def hybrid_search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    alpha: float = DEFAULT_ALPHA,
    metadata_filter: dict | None = None,
    candidates: int = 15,
) -> list[dict]:
    query_vec = json.dumps(embed_text(query))
    filter_json = json.dumps(metadata_filter) if metadata_filter else None


    sql = """
    WITH query_fts AS (
        SELECT NULLIF(
            replace(plainto_tsquery('spanish', %(query)s)::text, ' & ', ' | '),
            ''
        )::tsquery AS tsq
    ),
    semantic AS (
        SELECT id,
               ROW_NUMBER() OVER (ORDER BY embedding <=> %(vec)s::vector) AS rank_s,
               1 - (embedding <=> %(vec)s::vector) AS cosine_sim
        FROM documents
        WHERE (%(filter)s::jsonb IS NULL OR metadata @> %(filter)s::jsonb)
        ORDER BY embedding <=> %(vec)s::vector
        LIMIT %(candidates)s
    ),
    lexical AS (
        SELECT d.id,
               ROW_NUMBER() OVER (
                   ORDER BY ts_rank(d.fts, q.tsq, 32) DESC
               ) AS rank_l,
               ts_rank(d.fts, q.tsq, 32) AS lex_score
        FROM documents d, query_fts q
        WHERE q.tsq IS NOT NULL
          AND d.fts @@ q.tsq
          AND (%(filter)s::jsonb IS NULL OR d.metadata @> %(filter)s::jsonb)
        ORDER BY lex_score DESC
        LIMIT %(candidates)s
    )
    SELECT d.id,
           d.content,
           d.metadata,
           COALESCE(s.cosine_sim, 0.0) AS cosine_sim,
           COALESCE(l.lex_score, 0.0) AS lex_score,
           (%(alpha)s * COALESCE(1.0 / (60 + s.rank_s), 0.0))
             + ((1.0 - %(alpha)s) * COALESCE(1.0 / (60 + l.rank_l), 0.0)) AS rrf_score
    FROM semantic s
    FULL OUTER JOIN lexical l ON s.id = l.id
    JOIN documents d ON d.id = COALESCE(s.id, l.id)
    ORDER BY rrf_score DESC
    LIMIT %(top_k)s;
    """

    params = {
        "vec": query_vec,
        "query": query,
        "filter": filter_json,
        "candidates": candidates,
        "alpha": alpha,
        "top_k": top_k,
    }

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    return [
        {
            "id": r[0],
            "content": r[1],
            "metadata": r[2],
            "cosine_sim": float(r[3]),
            "lex_score": float(r[4]),
            "rrf_score": float(r[5]),
        }
        for r in rows
    ]