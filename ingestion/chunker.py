import re
from dataclasses import dataclass


@dataclass
class DocumentChunk:
    content: str
    header: str
    section: str
    split_level: str
    token_count: int
    page_start: int
    page_end: int


def count_tokens(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text))


def _unwrap_visual_lines(text: str, structural_starts: list[re.Pattern]) -> str:
    """Une saltos de línea visuales del PDF sin romper cabeceras ni listas del perfil."""
    def _is_boundary(line: str) -> bool:
        return any(p.match(line) for p in structural_starts)

    out: list[str] = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            out.append("")
            continue
        if not out or out[-1] == "" or _is_boundary(s) or _is_boundary(out[-1]):
            out.append(s)
        elif re.search(r"[.!?:;]$", out[-1]):
            out.append(s)
        else:
            out[-1] = f"{out[-1]} {s}"
    return "\n".join(out)


def clean_page_text(text: str, structural_starts: list[re.Pattern]) -> str:
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    text = re.sub(r"(?im)^.{0,120}\b(?:p[áa]gina|page)\s+\d+\s*(?:de|of|/)\s*\d+\s*$", "", text)
    text = re.sub(r"(?im)^\s*\d+\s*$", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = _unwrap_visual_lines(text, structural_starts)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_by_token_limit(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    pieces: list[str] = []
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
    subsection_re: re.Pattern | None,
    punctuation_res: list[re.Pattern],
    level_idx: int = 0,
) -> list[tuple[str, str]]:
    text = text.strip()
    if not text:
        return []
    if count_tokens(text) <= max_tokens:
        return [(text, "structural_regex" if level_idx == 0 else "punctuation")]

    # Prioridad 1B: subapartados definidos en el perfil
    if level_idx == 0:
        if subsection_re is not None:
            parts = [p.strip() for p in subsection_re.split(text) if p.strip()]
            if len(parts) > 1:
                merged = _merge_units(parts, max_tokens, overlap_tokens, joiner="\n")
                results = []
                for m in merged:
                    if count_tokens(m) <= max_tokens:
                        results.append((m, "subsection_regex"))
                    else:
                        results.extend(
                            _split_body_priority(m, max_tokens, overlap_tokens, subsection_re, punctuation_res, level_idx=1)
                        )
                return results
        level_idx = 1

    # Prioridad 2: cascada de puntuación
    punct_idx = level_idx - 1
    if punct_idx < len(punctuation_res):
        pattern = punctuation_res[punct_idx]
        parts = [p.strip() for p in pattern.split(text) if p.strip()]
        if len(parts) > 1:
            joiner = "\n\n" if punct_idx == 0 else ("\n" if punct_idx == 1 else " ")
            merged = _merge_units(parts, max_tokens, overlap_tokens, joiner=joiner)
            results = []
            for m in merged:
                if count_tokens(m) <= max_tokens:
                    results.append((m, "punctuation"))
                else:
                    results.extend(
                        _split_body_priority(
                            m, max_tokens, overlap_tokens, subsection_re, punctuation_res, level_idx=level_idx + 1
                        )
                    )
            return results
        return _split_body_priority(
            text, max_tokens, overlap_tokens, subsection_re, punctuation_res, level_idx=level_idx + 1
        )

    # Prioridad 3: límite estricto de tokens
    return [(p, "token_limit") for p in _split_by_token_limit(text, max_tokens, overlap_tokens)]


def chunk_document(pages: list[tuple[int, str]], profile: dict) -> list[DocumentChunk]:
    max_tokens = int(profile.get("max_tokens", 240))
    overlap_tokens = int(profile.get("overlap_tokens", 25))

    structural_re = re.compile(profile["structural_regex"]) if profile.get("structural_regex") else None
    header_re = re.compile(profile["header_regex"]) if profile.get("header_regex") else None
    chapter_only_re = re.compile(profile["chapter_only_regex"]) if profile.get("chapter_only_regex") else None
    subsection_re = re.compile(profile["subsection_regex"]) if profile.get("subsection_regex") else None
    punctuation_res = [re.compile(p) for p in profile.get("punctuation_cascade", ["\\n{2,}", "(?<=[.!?])\\s+"])]

    boundary_res = [p for p in (structural_re, subsection_re) if p is not None]

    full_parts: list[str] = []
    page_spans: list[tuple[int, int, int]] = []
    cursor = 0

    for page_num, raw_text in pages:
        cleaned = clean_page_text(raw_text, boundary_res)
        if not cleaned:
            continue
        start = cursor
        full_parts.append(cleaned)
        cursor += len(cleaned)
        page_spans.append((start, cursor, page_num))
        cursor += 2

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

    if structural_re is not None:
        boundaries = [m.start() for m in structural_re.finditer(full_text)]
        if not boundaries or boundaries[0] > 0:
            boundaries = [0] + boundaries
        boundaries.append(len(full_text))
    else:
        boundaries = [0, len(full_text)]

    chunks: list[DocumentChunk] = []
    current_section = "General"

    for i in range(len(boundaries) - 1):
        b_start, b_end = boundaries[i], boundaries[i + 1]
        raw_block = full_text[b_start:b_end].strip()
        if not raw_block:
            continue

        if chapter_only_re and chapter_only_re.match(raw_block) and count_tokens(raw_block) <= 35:
            current_section = " ".join(raw_block.split())[:140]
            continue

        header_match = header_re.match(raw_block) if header_re else None
        if header_match:
            header_title = " ".join(header_match.group(1).split())[:140]
            body = raw_block[header_match.end():].strip()
        else:
            first_line = raw_block.splitlines()[0].strip()
            header_title = first_line[:140] if (structural_re and structural_re.match(first_line)) else "General"
            body = raw_block

        p_start, p_end = find_pages(b_start, b_end)

        if count_tokens(raw_block) <= max_tokens or not body:
            chunks.append(
                DocumentChunk(
                    content=raw_block,
                    header=header_title,
                    section=current_section,
                    split_level="structural_regex",
                    token_count=count_tokens(raw_block),
                    page_start=p_start,
                    page_end=p_end,
                )
            )
            continue

        prefix = f"{header_title}\n" if header_match else ""
        budget = max(50, max_tokens - count_tokens(prefix))
        sub_pieces = _split_body_priority(body, budget, overlap_tokens, subsection_re, punctuation_res)

        for piece, level in sub_pieces:
            final_text = f"{prefix}{piece}".strip()
            chunks.append(
                DocumentChunk(
                    content=final_text,
                    header=header_title,
                    section=current_section,
                    split_level=level,
                    token_count=count_tokens(final_text),
                    page_start=p_start,
                    page_end=p_end,
                )
            )

    return chunks