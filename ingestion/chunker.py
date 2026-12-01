import re
from dataclasses import dataclass


@dataclass
class LegalChunk:
    content: str
    article: str
    section: str
    split_level: str
    token_count: int
    page_start: int
    page_end: int


ORDINAL_WORDS = (
    r"(?:primero|primera|segundo|segunda|tercero|tercera|cuarto|cuarta|"
    r"quinto|quinta|sexto|sexta|s[ée]ptimo|s[ée]ptima|octavo|octava|"
    r"noveno|novena|d[ée]cimo|d[ée]cima|und[ée]cimo|duod[ée]cimo|[úu]nico|[úu]nica)"
)

# Prioridad 1A: Artículos (numéricos, ordinales en letra o formato "12. art."), Disposiciones y Capítulos
LEVEL_1_STRUCTURAL = re.compile(
    rf"(?im)(?=^(?:"
    rf"Art[íi]culo\s+(?:\d+(?:\.\d+)*[ºª]?|{ORDINAL_WORDS})\b|"
    rf"Art\.\s*(?:\d+(?:\.\d+)*[ºª]?|{ORDINAL_WORDS})\s*[\.\-—:]|"
    rf"\d+(?:\.\d+)*\.\s*art\b|"
    rf"Disposici[óo]n\s+(?:adicional|transitoria|derogatoria|final)\b|"
    rf"(?:T[ÍI]TULO|CAP[ÍI]TULO|SECCI[ÓO]N)\s+(?:[IVXLCDM\d]+|{ORDINAL_WORDS})\b"
    rf"))"
)

CHAPTER_ONLY_RE = re.compile(
    rf"(?is)^(?:T[ÍI]TULO|CAP[ÍI]TULO|SECCI[ÓO]N)\s+(?:[IVXLCDM\d]+|{ORDINAL_WORDS})[^\n]*(?:\n[^\n]{{1,120}})?$"
)

ARTICLE_HEADER_RE = re.compile(
    rf"(?im)^("
    rf"Art[íi]culo\s+(?:\d+(?:\.\d+)*[ºª]?|{ORDINAL_WORDS})[^\n]*|"
    rf"Art\.\s*(?:\d+(?:\.\d+)*[ºª]?|{ORDINAL_WORDS})\s*[\.\-—:][^\n]*|"
    rf"\d+(?:\.\d+)*\.\s*art[^\n]*|"
    rf"Disposici[óo]n\s+(?:adicional|transitoria|derogatoria|final)[^\n]*"
    rf")"
)

# Prioridad 1B: Subapartados (admite también erratas tipo "3-.")
LEVEL_2_SUBSECTION = re.compile(r"(?m)(?=^(?:\d+(?:\.\d+)*\s*(?:\.-|-\.|[.\-)])\s+|[a-z]\)\s+))")

# Prioridad 2: Cascada de puntuación (sin cortar párrafos ya unidos por líneas visuales)
LEVEL_3_PUNCTUATION = [
    re.compile(r"\n{2,}"),           # Párrafos
    re.compile(r"\n+"),              # Saltos de línea reales
    re.compile(r"(?<=[.!?])\s+"),    # Fin de oración
    re.compile(r"(?<=[;:])\s+"),     # Punto y coma / dos puntos
    re.compile(r"(?<=,)\s+"),        # Comas
]

_STRUCTURAL_LINE_START = re.compile(
    rf"(?i)^(?:"
    rf"Art[íi]culo\s+(?:\d+|{ORDINAL_WORDS})\b|"
    rf"Art\.\s*(?:\d+|{ORDINAL_WORDS})\s*[\.\-—:]|"
    rf"\d+(?:\.\d+)*\.\s*art\b|"
    rf"Disposici[óo]n\s+(?:adicional|transitoria|derogatoria|final)\b|"
    rf"(?:T[ÍI]TULO|CAP[ÍI]TULO|SECCI[ÓO]N)\s+(?:[IVXLCDM\d]+|{ORDINAL_WORDS})\b|"
    rf"\d+(?:\.\d+)*\s*(?:\.-|-\.|[.\-)])\s+|"
    rf"[a-z]\)\s+|[-•]\s+"
    rf")"
)


def count_tokens(text: str) -> int:
    """Conteo ligero de tokens (palabras + signos) sin dependencias pesadas."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def _unwrap_visual_lines(text: str) -> str:
    """Une saltos de línea visuales del PDF dentro de un mismo párrafo sin tocar cabeceras."""
    out: list[str] = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            out.append("")
            continue
        if not out or out[-1] == "" or _STRUCTURAL_LINE_START.match(s) or _STRUCTURAL_LINE_START.match(out[-1]):
            out.append(s)
        elif re.search(r"[.!?:;]$", out[-1]):
            out.append(s)
        else:
            out[-1] = f"{out[-1]} {s}"
    return "\n".join(out)


def clean_pdf_page(text: str) -> str:
    """Limpia guiones de fin de línea, números de página y une líneas partidas por el PDF."""
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    text = re.sub(r"(?im)^\s*(?:p[áa]gina\s*)?\d+(?:\s*(?:de|/)\s*\d+)?\s*$", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = _unwrap_visual_lines(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_by_token_limit(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Prioridad 3: corte estricto por cantidad de tokens o fin de texto."""
    words = text.split()
    if not words:
        return []
    pieces = []
    start = 0
    while start < len(words):
        end = start
        current: list[str] = []
        while end < len(words):
            candidate = " ".join(current + [words[end]])
            if current and count_tokens(candidate) > max_tokens:
                break
            current.append(words[end])
            end += 1
        pieces.append(" ".join(current))
        if end >= len(words):
            break
        step_back = max(1, min(overlap_tokens, len(current) - 1)) if len(current) > 1 else 0
        start = max(start + 1, end - step_back)
    return pieces


def _merge_units(units: list[str], max_tokens: int, overlap_tokens: int, joiner: str = " ") -> list[str]:
    """Agrupa unidades contiguas hasta llenar max_tokens aplicando solape controlado."""
    chunks: list[str] = []
    current = ""
    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        candidate = f"{current}{joiner}{unit}".strip() if current else unit
        if count_tokens(candidate) <= max_tokens:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if chunks and overlap_tokens > 0:
                prev_words = chunks[-1].split()
                overlap_text = " ".join(prev_words[-overlap_tokens:])
                with_overlap = f"{overlap_text} {unit}".strip()
                current = with_overlap if count_tokens(with_overlap) <= max_tokens else unit
            else:
                current = unit
    if current:
        chunks.append(current)
    return chunks


def _split_body_priority(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    level_idx: int = 0,
) -> list[tuple[str, str]]:
    text = text.strip()
    if not text:
        return []
    if count_tokens(text) <= max_tokens:
        return [(text, "article_regex" if level_idx == 0 else "punctuation")]

    # Prioridad 1B: subapartados (1., 2., a), b))
    if level_idx == 0:
        parts = [p.strip() for p in LEVEL_2_SUBSECTION.split(text) if p.strip()]
        if len(parts) > 1:
            merged = _merge_units(parts, max_tokens, overlap_tokens, joiner="\n")
            results = []
            for m in merged:
                if count_tokens(m) <= max_tokens:
                    results.append((m, "subsection_regex"))
                else:
                    results.extend(_split_body_priority(m, max_tokens, overlap_tokens, level_idx=1))
            return results
        level_idx = 1

    # Prioridad 2: cascada de puntuación
    punct_idx = level_idx - 1
    if punct_idx < len(LEVEL_3_PUNCTUATION):
        pattern = LEVEL_3_PUNCTUATION[punct_idx]
        parts = [p.strip() for p in pattern.split(text) if p.strip()]
        if len(parts) > 1:
            joiner = "\n\n" if punct_idx == 0 else ("\n" if punct_idx == 1 else " ")
            merged = _merge_units(parts, max_tokens, overlap_tokens, joiner=joiner)
            results = []
            for m in merged:
                if count_tokens(m) <= max_tokens:
                    results.append((m, "punctuation"))
                else:
                    results.extend(_split_body_priority(m, max_tokens, overlap_tokens, level_idx=level_idx + 1))
            return results
        return _split_body_priority(text, max_tokens, overlap_tokens, level_idx=level_idx + 1)

    # Prioridad 3: límite de tokens
    return [(p, "token_limit") for p in _split_by_token_limit(text, max_tokens, overlap_tokens)]


def chunk_legal_document(
    pages: list[tuple[int, str]],
    max_tokens: int = 240,
    overlap_tokens: int = 25,
) -> list[LegalChunk]:
    """
    Aplica chunking jerárquico por prioridad sobre el documento completo,
    preservando el rango exacto de páginas y reinyectando cabeceras de artículo.
    """
    full_parts: list[str] = []
    page_spans: list[tuple[int, int, int]] = []
    cursor = 0

    for page_num, raw_text in pages:
        cleaned = clean_pdf_page(raw_text)
        if not cleaned:
            continue
        start = cursor
        full_parts.append(cleaned)
        cursor += len(cleaned)
        page_spans.append((start, cursor, page_num))
        cursor += 2  # longitud de "\n\n" separador entre páginas

    full_text = "\n\n".join(full_parts)
    if not full_text:
        return []

    def find_pages(start_pos: int, end_pos: int) -> tuple[int, int]:
        p_start = page_spans[0][2]
        p_end = p_start
        for s, e, pnum in page_spans:
            if s <= start_pos < e:
                p_start = pnum
            if s < end_pos <= e:
                p_end = pnum
        return p_start, max(p_start, p_end)

    matches = list(LEVEL_1_STRUCTURAL.finditer(full_text))
    boundaries = [m.start() for m in matches]
    if not boundaries or boundaries[0] > 0:
        boundaries = [0] + boundaries
    boundaries.append(len(full_text))

    chunks: list[LegalChunk] = []
    current_section = "General"

    for i in range(len(boundaries) - 1):
        b_start, b_end = boundaries[i], boundaries[i + 1]
        raw_block = full_text[b_start:b_end].strip()
        if not raw_block:
            continue

        # Actualizar contexto de Capítulo/Título sin generar un chunk huérfano
        if CHAPTER_ONLY_RE.match(raw_block) and count_tokens(raw_block) <= 35:
            current_section = " ".join(raw_block.split())[:140]
            continue

        header_match = ARTICLE_HEADER_RE.match(raw_block)
        if header_match:
            article_header = " ".join(header_match.group(1).split())[:140]
            body = raw_block[header_match.end():].strip()
        else:
            article_header = "Preámbulo / General"
            body = raw_block

        p_start, p_end = find_pages(b_start, b_end)

        # Si el artículo entero entra en el límite, se conserva completo
        if count_tokens(raw_block) <= max_tokens or not body:
            chunks.append(
                LegalChunk(
                    content=raw_block,
                    article=article_header,
                    section=current_section,
                    split_level="article_regex",
                    token_count=count_tokens(raw_block),
                    page_start=p_start,
                    page_end=p_end,
                )
            )
            continue

        # Si hay que dividir el artículo, anteponer su cabecera a cada sub-chunk
        prefix = f"{article_header}\n" if header_match else ""
        budget = max(50, max_tokens - count_tokens(prefix))
        sub_pieces = _split_body_priority(body, max_tokens=budget, overlap_tokens=overlap_tokens)

        for piece, level in sub_pieces:
            final_text = f"{prefix}{piece}".strip()
            chunks.append(
                LegalChunk(
                    content=final_text,
                    article=article_header,
                    section=current_section,
                    split_level=level,
                    token_count=count_tokens(final_text),
                    page_start=p_start,
                    page_end=p_end,
                )
            )

    return chunks