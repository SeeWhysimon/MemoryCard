from __future__ import annotations


def render_recent_chunks(chunks: list[str], max_chars: int, marker: str) -> str:
    """Render the most recent complete chunks without slicing through a chunk.

    ``max_chars`` is a soft limit when the newest chunk alone is larger than the
    budget: preserving a complete latest step takes priority over truncating it.
    """

    if not chunks:
        return ""

    rendered = "\n".join(chunks)
    if len(rendered) <= max_chars:
        return rendered

    kept = [chunks[-1]]
    for chunk in reversed(chunks[:-1]):
        candidate = "\n".join([chunk, *kept])
        if len(marker) + len(candidate) > max_chars:
            break
        kept.insert(0, chunk)

    body = "\n".join(kept)
    if len(kept) == len(chunks):
        return body
    return marker + body
