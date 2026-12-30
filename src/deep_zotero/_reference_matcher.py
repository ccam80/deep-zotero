"""Link tables and figures to the text in which they are mentioned."""
from __future__ import annotations

import re
from bisect import bisect_right

from .models import Chunk, ExtractedFigure, ExtractedTable

_TABLE_WORDS = r"(?i:tables?|tab\.)"
_FIGURE_WORDS = r"(?i:figures?|figs?\.?)"


def link_references(
    full_markdown: str,
    chunks: list[Chunk],
    tables: list[ExtractedTable],
    figures: list[ExtractedFigure],
) -> None:
    """Set the reference chunk and context of each table and figure, in place.

    Use the first chunk in which you can find the number of the table or figure, or the
    first chunk of its page if there is none.

    Parameters
    ----------
    full_markdown : str
        Text of the document.
    chunks : list of Chunk
        Text chunks of the document, in order.
    tables : list of ExtractedTable
        Tables to link.
    figures : list of ExtractedFigure
        Figures to link.
    """
    starts = [chunk.char_start for chunk in chunks]
    first_on_page: dict[int, Chunk] = {}
    for chunk in chunks:
        first_on_page.setdefault(chunk.page_num, chunk)

    for words, visuals in ((_TABLE_WORDS, tables), (_FIGURE_WORDS, figures)):
        for visual in visuals:
            chunk = first_on_page.get(visual.page_num)
            if visual.number and chunks:
                # Match "4a" for figure 4, but not "41", "4.2" or "4A".
                mention = re.search(
                    rf"\b{words}\s*{re.escape(visual.number)}(?![0-9A-Z]|\.\d)", full_markdown,
                )
                if mention:
                    chunk = chunks[max(0, bisect_right(starts, mention.start()) - 1)]
            if chunk is not None:
                visual.reference_chunk = chunk.chunk_index
                visual.reference_context = chunk.text
