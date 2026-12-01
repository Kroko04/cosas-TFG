import json
import os
import re
from typing import AsyncGenerator
import httpx
from dotenv import load_dotenv

from config.loader import load_config

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b")

DEFAULT_SYSTEM_PROMPT = (
    "Eres un asistente documental riguroso.\n"
    "Responde únicamente usando los datos que aparecen en el CONTEXTO.\n\n"
    "Reglas obligatorias:\n"
    "1. No inventes información ni uses conocimientos externos al CONTEXTO.\n"
    "2. Si la fuente indica una sección o artículo, menciónalo brevemente.\n"
    "3. Añade el número de fuente al final de cada dato, por ejemplo [1].\n"
    '4. Si el contexto no contiene información suficiente, responde exactamente: '
    '"No encuentro información suficiente en los documentos cargados para responder a esa pregunta."'
)


def get_system_prompt() -> str:
    """Lee el system_prompt desde config/rag_config.json para mantener el motor agnóstico al dominio."""
    try:
        cfg = load_config()
        return cfg.get("assistant", {}).get("system_prompt", DEFAULT_SYSTEM_PROMPT)
    except Exception:
        return DEFAULT_SYSTEM_PROMPT


def _extract_header(meta: dict) -> str:
    return (
        meta.get("header")
        or meta.get("article")
        or meta.get("section")
        or meta.get("source", "documento")
    )


def build_context(chunks: list[dict]) -> str:
    blocks = []
    for idx, ch in enumerate(chunks, start=1):
        meta = ch["metadata"]
        header = _extract_header(meta)
        page = meta.get("page", "?")
        blocks.append(f"FUENTE [{idx}] | {header} (pág. {page}):\n{ch['content']}")
    return "\n\n---\n\n".join(blocks)


def expand_citations(text: str, chunks: list[dict]) -> str:
    """Reemplaza [1], [2]... por la referencia exacta al encabezado/sección y página."""
    def _replace(match: re.Match) -> str:
        idx = int(match.group(1))
        if 1 <= idx <= len(chunks):
            meta = chunks[idx - 1]["metadata"]
            header = _extract_header(meta)
            short_header = header.split("—")[0].split(".-")[0].strip()
            page = meta.get("page", "?")
            return f" **[{short_header}, pág. {page}]**"
        return match.group(0)

    return re.sub(r"\[(\d+)\]", _replace, text)


async def stream_answer(question: str, chunks: list[dict]) -> AsyncGenerator[str, None]:
    context = build_context(chunks)
    system_prompt = get_system_prompt()
    user_prompt = (
        f"CONTEXTO:\n{context}\n\n"
        f"PREGUNTA:\n{question}\n\n"
        "Responde solo con el CONTEXTO y añade obligatoriamente [1], [2], etc. al final de cada dato."
    )

    payload = {
        "model": LLM_MODEL,
        "stream": True,
        "options": {"temperature": 0.1},
        "messages": [
            {"role": "system", "content": system_prompt},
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