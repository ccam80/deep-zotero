"""Save figure images and manage their folders."""
from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)


def figures_root(chroma_db_path: Path) -> Path:
    """Return the folder for the figure images of an index."""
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
        New path inside the paper's own folder. The folder is not created.
    """
    return root / item_key / uuid.uuid4().hex[:12]


def discard_image_dir(image_dir: Path) -> None:
    """Delete the images of one extraction, and the paper's folder if it is then empty."""
    _delete_tree(image_dir)
    try:
        image_dir.parent.rmdir()
    except OSError:
        pass  # We keep the paper's folder if there are other images in it.


def keep_only_image_dir(image_dir: Path) -> None:
    """Delete the images of every other extraction of the same paper."""
    if not image_dir.parent.is_dir():
        return
    for other in image_dir.parent.iterdir():
        if other.is_dir() and other.name != image_dir.name:
            _delete_tree(other)


def delete_paper_images(root: Path, item_key: str) -> None:
    """Delete every saved image of a paper."""
    _delete_tree(root / item_key)


def _delete_tree(folder: Path) -> None:
    """Delete a folder, and log a warning if some of it cannot be deleted."""
    shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        logger.warning(f"Could not delete all of {folder}")


def own_image_path(root: Path, item_key: str, image_path: str) -> str:
    """Return an image path if it is in the paper's own folder, otherwise an empty string.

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
        ``image_path``, or "" if there is no such file in the paper's folder.
    """
    if not image_path or not item_key:
        return ""
    path = Path(image_path)
    if path.is_file() and path.resolve().is_relative_to((root / item_key).resolve()):
        return image_path
    return ""


def render_figure(
    doc: pymupdf.Document,
    page_num: int,
    bbox: tuple[float, float, float, float],
    images_dir: Path,
    fig_index: int,
    *,
    dpi: int = 150,
) -> Path | None:
    """Render a figure region to PNG.

    Args:
        doc: Open pymupdf.Document.
        page_num: 1-indexed page number.
        bbox: Figure bounding box (x0, y0, x1, y1).
        images_dir: Directory to save the PNG.
        fig_index: Figure index for filename.
        dpi: Rendering DPI.

    Returns:
        Output path or None on failure.
    """
    try:
        page = doc[page_num - 1]
        rect = pymupdf.Rect(bbox)
        pix = page.get_pixmap(clip=rect, dpi=dpi)
        fname = f"fig_p{page_num:03d}_{fig_index:02d}.png"
        images_dir.mkdir(parents=True, exist_ok=True)
        out_path = images_dir / fname
        pix.save(str(out_path))
        return out_path
    except Exception as e:
        logger.warning("Failed to render figure %d on page %d: %s",
                       fig_index, page_num, e)
        return None
