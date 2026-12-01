import json
import os
from typing import AsyncGenerator
import httpx
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b")

SYSTEM_PROMPT = """Eres un asistente académico especializado en normativa universitaria.
Responde únicamente usando la información literal de los fragmentos del CONTEXTO.

Reglas estrictas:
1. Al final de cada dato o condición, añade la cita exacta en formato [Art. X, pág. Y].
2. Incluye siempre todas las condiciones o excepciones que indique el artículo.
3. Si el contexto no contiene información suficiente, responde exactamente: "No encuentro información suficiente en los documentos cargados para responder a esa pregunta."
4. No inventes plazos ni cifras.

Ejemplo de respuesta esperada:
El plazo para renunciar a la evaluación continua en asignaturas cuatrimestrales es de 9 semanas desde el inicio del cuatrimestre, presentando un escrito al profesorado [Art. 8.3, pág. 5]."""


def build_context(chunks: list[dict]) -> str:
    blocks = []
    for idx, ch in enumerate(chunks, start=1):
        meta = ch["metadata"]
        source = meta.get("source", "desconocido")
        article = meta.get("article", "s/a")
        page = meta.get("page", "?")
        blocks.append(
            f"[Fragmento {idx} | source: {source} | article: {article} | page: {page}]\n{ch['content']}"
        )
    return "\n\n---\n\n".join(blocks)


async def stream_answer(question: str, chunks: list[dict]) -> AsyncGenerator[str, None]:
    context = build_context(chunks)
    user_prompt = f"CONTEXTO:\n{context}\n\nPREGUNTA:\n{question}"

    payload = {
        "model": LLM_MODEL,
        "stream": True,
        "options": {"temperature": 0.1},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }

    async with httpx.AsyncClient(timeout=180.0) as client:
        async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                token = data.get("message", {}).get("content", "")
                if token:
                    yield token