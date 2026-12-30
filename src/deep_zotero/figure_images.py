"""Manage the folders of saved figure images."""
from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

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
