"""Read items from the Zotero application running on this computer."""
import json
import re
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_API_URL = "http://127.0.0.1:23119/api"

NON_BIBLIOGRAPHIC_TYPES = {"note", "attachment", "annotation"}

# Map the API's names for stored files to the linkMode numbers in Zotero's database.
STORED_LINK_MODES = {"imported_file": 0, "imported_url": 1}

KEYS_PER_REQUEST = 200

TIMEOUT_SECONDS = 120


class ZoteroUnavailableError(RuntimeError):
    """Raised when neither Zotero's database nor its local API can be read."""


class ZoteroLocalApi:
    """
    Read-only access to the library of the Zotero running on this computer.

    Parameters
    ----------
    base_url : str
        Address of the local API, without a trailing slash.
    """

    def __init__(self, base_url: str = DEFAULT_API_URL):
        self.base_url = base_url
        # Bypass any configured proxy, because Zotero only listens on this computer.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _get(self, path: str, **params: str) -> list[dict]:
        """Return the decoded JSON at ``path``, or raise ZoteroUnavailableError."""
        url = f"{self.base_url}{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params, safe=",")
        try:
            with self._opener.open(url, timeout=TIMEOUT_SECONDS) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            if e.code == 403:
                raise ZoteroUnavailableError(
                    "Zotero is open but its local API is turned off. In Zotero, open "
                    "Settings > Advanced and tick 'Allow other applications on this "
                    "computer to communicate with Zotero', or close Zotero, then retry."
                ) from e
            raise ZoteroUnavailableError(
                f"Zotero's local API returned HTTP {e.code} for {path}."
            ) from e
        except (OSError, ValueError) as e:
            raise ZoteroUnavailableError(
                f"Zotero's database is locked, but its local API at {self.base_url} "
                f"could not be read ({e}). If Zotero is starting or closing, wait and "
                "retry. Otherwise close Zotero and retry."
            ) from e

    def fetch_rows(
        self,
        item_keys: list[str] | None = None,
        title_pattern: re.Pattern | None = None,
    ) -> list[dict]:
        """
        Return one row per stored PDF, with its parent item's metadata.

        Parameters
        ----------
        item_keys : list of str, optional
            Return rows for these items only.
        title_pattern : re.Pattern, optional
            Return rows only for items whose title matches.

        Returns
        -------
        list of dict
            Rows with the column names of ``ZoteroClient.ITEMS_WITH_PDFS_SQL``,
            each item's oldest PDF first.
        """
        libraries = ["/users/0"]
        libraries += [f"/groups/{group['id']}" for group in self._get("/users/0/groups")]

        rows = []
        for library in libraries:
            rows += self._fetch_library_rows(library, item_keys, title_pattern)
        return rows

    def _fetch_library_rows(
        self,
        library: str,
        item_keys: list[str] | None,
        title_pattern: re.Pattern | None,
    ) -> list[dict]:
        """Return the PDF rows for one library, in the format of ``fetch_rows``."""
        keys = item_keys
        if keys is None:
            keys = [
                item["key"]
                for item in self._get(f"{library}/items/top")
                if item["data"]["itemType"] not in NON_BIBLIOGRAPHIC_TYPES
                and (title_pattern is None or title_pattern.search(_title(item)))
            ]

        # Zotero returns the requested items together with their attachments.
        fetched = {}
        for start in range(0, len(keys), KEYS_PER_REQUEST):
            batch = ",".join(keys[start:start + KEYS_PER_REQUEST])
            for item in self._get(f"{library}/items", itemKey=batch):
                fetched[item["key"]] = item

        pdfs = [item for item in fetched.values() if _is_stored_pdf(item)]
        if not pdfs:
            return []
        pdfs.sort(key=lambda pdf: (pdf["data"]["dateAdded"], pdf["key"]))

        collections = {
            c["key"]: c["data"]["name"] for c in self._get(f"{library}/collections")
        }
        rows = []
        for pdf in pdfs:
            parent = fetched.get(pdf["data"].get("parentItem"))
            if parent is None or parent["data"]["itemType"] in NON_BIBLIOGRAPHIC_TYPES:
                continue
            if title_pattern is not None and not title_pattern.search(_title(parent)):
                continue
            rows.append(_row(parent, pdf, collections))
        return rows


def _title(item: dict) -> str:
    """Return the item's title, or a placeholder if it has none."""
    return item["data"].get("title") or "[No Title]"


def _is_stored_pdf(item: dict) -> bool:
    """Return True for a PDF attachment kept in Zotero's storage folder."""
    data = item["data"]
    return (
        data["itemType"] == "attachment"
        and data.get("contentType") == "application/pdf"
        and data.get("linkMode") in STORED_LINK_MODES
        and bool(data.get("filename"))
    )


def _authors(creators: list[dict]) -> str:
    """Return "Last, F." for one creator and "Last et al." for several."""
    if not creators:
        return "[No Author]"
    first = creators[0]
    # Zotero stores an institution under "name" instead of a first and last name.
    last_name = first.get("lastName") or first.get("name") or ""
    if len(creators) > 1:
        return f"{last_name} et al."
    first_name = first.get("firstName")
    return f"{last_name}, {first_name[0]}." if first_name else last_name


def _row(parent: dict, pdf: dict, collections: dict[str, str]) -> dict:
    """Return the row for one PDF and the item it belongs to."""
    data = parent["data"]
    year = parent.get("meta", {}).get("parsedDate", "")[:4]
    return {
        "itemKey": parent["key"],
        "title": _title(parent),
        "authors": _authors(data.get("creators", [])),
        "year": int(year) if year.isdigit() else None,
        "publication": data.get("publicationTitle", ""),
        "doi": data.get("DOI", ""),
        "citationKey": data.get("citationKey", ""),
        "tags": "; ".join(tag["tag"] for tag in data.get("tags", [])),
        "collections": "; ".join(
            collections[key] for key in data.get("collections", []) if key in collections
        ),
        "attachmentKey": pdf["key"],
        "linkMode": STORED_LINK_MODES[pdf["data"]["linkMode"]],
        "path": f"storage:{pdf['data']['filename']}",
    }
