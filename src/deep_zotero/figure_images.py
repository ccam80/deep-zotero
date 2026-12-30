"""Folders for saved figure images, and matching of stored figures to detected ones."""
from __future__ import annotations

import logging
import re
import shutil
import uuid
from pathlib import Path

from .feature_extraction.captions import _parse_caption_number
from .models import ExtractedFigure

logger = logging.getLogger(__name__)

_IMAGE_NAME_RE = re.compile(r"^fig_p\d+_(\d+)\.png$")


def figures_root(chroma_db_path: Path) -> Path:
    """Return the folder that holds the figure images of an index."""
    return Path(chroma_db_path).parent / "figures"


def new_image_dir(root: Path, item_key: str) -> Path:
    """Return an unused folder for the images of one extraction of a paper.

    Parameters
    ----------
    root : Path
        Folder returned by ``figures_root``.
    item_key : str
        Zotero item key of the paper.

    Returns
    -------
    Path
        Folder inside the paper's own folder. It does not exist yet.
    """
    return root / item_key / uuid.uuid4().hex[:12]


def discard_image_dir(image_dir: Path) -> None:
    """Delete the images of one extraction, and the paper's folder if that empties it."""
    _delete_tree(image_dir)
    try:
        image_dir.parent.rmdir()
    except OSError:
        pass  # Keep the paper's folder because it is missing or holds other images.


def keep_only_image_dir(image_dir: Path) -> None:
    """Delete the images of every other extraction of the same paper."""
    if not image_dir.parent.is_dir():
        return
    for other in image_dir.parent.iterdir():
        if other.is_dir() and other.name != image_dir.name:
            _delete_tree(other)


def _delete_tree(folder: Path) -> None:
    """Delete a folder, and log a warning if some of it cannot be deleted."""
    shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        logger.warning(f"Could not delete all of {folder}")


def own_image_path(root: Path, item_key: str, image_path: str) -> str:
    """Return an image path only if you can trust it to show the paper's own figure.

    Parameters
    ----------
    root : Path
        Folder returned by ``figures_root``.
    item_key : str
        Zotero item key of the paper.
    image_path : str
        Path stored with the figure.

    Returns
    -------
    str
        ``image_path`` if the file exists inside the paper's own folder, otherwise "".
    """
    if not image_path or not item_key:
        return ""
    path = Path(image_path)
    if path.is_file() and path.resolve().is_relative_to((root / item_key).resolve()):
        return image_path
    return ""


def _clean(caption: str | None) -> str:
    """Return a caption with its whitespace collapsed."""
    return " ".join((caption or "").split())


def match_figures(
    stored: list[dict], detected: list[ExtractedFigure]
) -> dict[int, ExtractedFigure]:
    """Pair the stored figures of one page with the figures detected on it.

    Pair two figures if they have the same caption, or if they have the same figure
    number and the same position on the page. Use each detected figure once.

    Parameters
    ----------
    stored : list of dict
        Metadata of the page's stored figures.
    detected : list of ExtractedFigure
        Figures detected on the page, with ``figure_index`` as the position on the page.

    Returns
    -------
    dict of int to ExtractedFigure
        Detected figure for each index into ``stored`` that has a certain match.
    """
    positions = []
    for meta in stored:
        name = _IMAGE_NAME_RE.match(re.split(r"[\\/]", meta.get("image_path", ""))[-1])
        positions.append(int(name[1]) if name else None)

    def same_caption(meta: dict, fig: ExtractedFigure) -> bool:
        caption = _clean(meta.get("caption"))
        return bool(caption) and caption == _clean(fig.caption)

    def same_number(meta: dict, fig: ExtractedFigure) -> bool:
        number = _parse_caption_number(_clean(meta.get("caption")))
        return bool(number) and number == _parse_caption_number(_clean(fig.caption))

    matches: dict[int, ExtractedFigure] = {}
    free = list(detected)

    # Match by position first so that figures with identical captions stay in order.
    for is_same in (same_caption, same_number):
        for i, meta in enumerate(stored):
            fig = next((f for f in free if f.figure_index == positions[i]), None)
            if i not in matches and fig is not None and is_same(meta, fig):
                matches[i] = fig
                free.remove(fig)

    # Accept a figure in a new position only if its caption is unique on both sides.
    for i, meta in enumerate(stored):
        if i in matches:
            continue
        figs = [f for f in free if same_caption(meta, f)]
        rivals = [
            j for j, other in enumerate(stored)
            if j not in matches and _clean(other.get("caption")) == _clean(meta.get("caption"))
        ]
        if len(figs) == 1 and len(rivals) == 1:
            matches[i] = figs[0]
            free.remove(figs[0])
    return matches
