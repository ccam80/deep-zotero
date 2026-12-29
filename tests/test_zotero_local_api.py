"""Read items from Zotero's local API while Zotero has its database locked."""
import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

import pytest

from deep_zotero.indexer import Indexer
from deep_zotero.zotero_api import ZoteroUnavailableError
from deep_zotero.zotero_client import ZoteroClient


def _parent(key: str, title: str, item_type: str = "journalArticle", **data) -> dict:
    return {
        "key": key,
        "meta": {"parsedDate": "2024-05"},
        "data": {"key": key, "itemType": item_type, "title": title, **data},
    }


def _pdf(key: str, parent: str, filename: str, added: str = "2024-01-01T00:00:00Z", **data) -> dict:
    return {
        "key": key,
        "data": {
            "key": key,
            "itemType": "attachment",
            "parentItem": parent,
            "contentType": "application/pdf",
            "linkMode": "imported_file",
            "filename": filename,
            "dateAdded": added,
            **data,
        },
    }


class FakeZotero:
    """Serve the parts of Zotero's local API that the client requests."""

    def __init__(self):
        self.libraries = {"/users/0": []}
        self.collections = {}
        self.enabled = True
        self.requests = []

        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                url = urlparse(self.path)
                fake.requests.append(url.path)
                body = fake.respond(url.path.removeprefix("/api"), parse_qs(url.query))
                self.send_response(200 if fake.enabled else 403)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/api"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def respond(self, path: str, query: dict) -> list[dict]:
        if path == "/users/0/groups":
            return [
                {"id": int(name.split("/")[-1])}
                for name in self.libraries
                if name.startswith("/groups/")
            ]
        library, _, resource = path.partition("/items")
        if path.endswith("/collections"):
            return self.collections.get(path.removesuffix("/collections"), [])
        items = self.libraries[library]
        if resource == "/top":
            return [i for i in items if "parentItem" not in i["data"]]
        keys = query["itemKey"][0].split(",")
        return [i for i in items if i["key"] in keys or i["data"].get("parentItem") in keys]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def zotero():
    fake = FakeZotero()
    yield fake
    fake.close()


@pytest.fixture
def locked_db(mock_zotero_db: Path):
    """Hold the lock that an open Zotero holds, with a -wal file present."""
    conn = sqlite3.connect(mock_zotero_db)
    conn.execute("PRAGMA locking_mode=EXCLUSIVE")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("INSERT INTO tags (name) VALUES ('uncheckpointed')")
    conn.commit()
    yield mock_zotero_db
    conn.close()


def _store_pdf(data_dir: Path, key: str, filename: str) -> Path:
    path = data_dir / "storage" / key / filename
    path.parent.mkdir(parents=True)
    path.write_bytes(b"%PDF-1.4\n")
    return path


class TestRouteSelection:
    def test_locked_database_is_read_through_the_api(self, locked_db, zotero):
        zotero.libraries["/users/0"] = [
            _parent("NEW00001", "Just Added"), _pdf("PDF00001", "NEW00001", "new.pdf")
        ]
        pdf = _store_pdf(locked_db.parent, "PDF00001", "new.pdf")

        items = ZoteroClient(locked_db.parent, zotero.url).get_all_items_with_pdfs()

        assert [(i.item_key, i.pdf_path) for i in items] == [("NEW00001", pdf)]

    def test_unlocked_database_is_read_without_the_api(self, mock_zotero_db, zotero):
        before = set(mock_zotero_db.parent.iterdir())

        items = ZoteroClient(mock_zotero_db.parent, zotero.url).get_all_items_with_pdfs()

        assert {i.item_key for i in items} == {"ABC12345", "DEF67890"}
        assert zotero.requests == []
        assert set(mock_zotero_db.parent.iterdir()) == before

    def test_changes_left_in_the_wal_are_read(self, mock_zotero_db, zotero):
        conn = sqlite3.connect(mock_zotero_db)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("UPDATE itemDataValues SET value = 'Renamed' WHERE valueID = 1")
        conn.commit()
        try:
            item = ZoteroClient(mock_zotero_db.parent, zotero.url).get_item("ABC12345")
        finally:
            conn.close()

        assert item.title == "Renamed"

    def test_disabled_api_is_an_error(self, locked_db, zotero):
        zotero.enabled = False

        with pytest.raises(ZoteroUnavailableError, match="turned off"):
            ZoteroClient(locked_db.parent, zotero.url).get_all_items_with_pdfs()

    def test_unreachable_api_is_an_error(self, locked_db, zotero):
        zotero.close()

        with pytest.raises(ZoteroUnavailableError, match="locked"):
            ZoteroClient(locked_db.parent, zotero.url).get_all_items_with_pdfs()


class TestApiItems:
    def _items(self, db: Path, zotero: FakeZotero, **filters) -> dict:
        client = ZoteroClient(db.parent, zotero.url)
        return {i.item_key: i for i in client.get_all_items_with_pdfs(**filters)}

    def test_metadata_is_read(self, locked_db, zotero):
        zotero.collections["/users/0"] = [{"key": "COL1", "data": {"name": "Hearts"}}]
        zotero.libraries["/users/0"] = [
            _parent(
                "ITEM0001", "Paper", DOI="10.1/x", citationKey="smith2024",
                publicationTitle="Journal", tags=[{"tag": "a"}, {"tag": "b"}],
                collections=["COL1"],
                creators=[{"firstName": "Jane", "lastName": "Smith"}],
            ),
            _pdf("PDF00001", "ITEM0001", "p.pdf"),
        ]

        item = self._items(locked_db, zotero)["ITEM0001"]

        assert (item.authors, item.year, item.doi) == ("Smith, J.", 2024, "10.1/x")
        assert (item.citation_key, item.publication) == ("smith2024", "Journal")
        assert (item.tags, item.collections) == ("a; b", "Hearts")

    @pytest.mark.parametrize("creators, expected", [
        ([], "[No Author]"),
        ([{"name": "World Health Organization"}], "World Health Organization"),
        ([{"firstName": "A", "lastName": "One"}, {"firstName": "B", "lastName": "Two"}], "One et al."),
    ])
    def test_author_formats(self, locked_db, zotero, creators, expected):
        zotero.libraries["/users/0"] = [
            _parent("ITEM0001", "Paper", creators=creators), _pdf("PDF00001", "ITEM0001", "p.pdf")
        ]

        assert self._items(locked_db, zotero)["ITEM0001"].authors == expected

    def test_filters_select_items(self, locked_db, zotero):
        zotero.libraries["/users/0"] = [
            _parent("ITEM0001", "Heart Rate"), _pdf("PDF00001", "ITEM0001", "1.pdf"),
            _parent("ITEM0002", "Electrodes"), _pdf("PDF00002", "ITEM0002", "2.pdf"),
            _parent("ITEM0003", "Heart Sounds"), _pdf("PDF00003", "ITEM0003", "3.pdf"),
        ]

        assert set(self._items(locked_db, zotero, item_keys=["ITEM0001", "ITEM0002"])) == {"ITEM0001", "ITEM0002"}
        assert set(self._items(locked_db, zotero, title_pattern="^heart")) == {"ITEM0001", "ITEM0003"}
        assert set(self._items(locked_db, zotero, item_keys=["ITEM0001", "ITEM0002"], title_pattern="heart")) == {"ITEM0001"}
        assert self._items(locked_db, zotero, item_keys=[]) == {}

    def test_every_batch_of_a_large_library_is_read(self, locked_db, zotero):
        keys = [f"ITEM{n:04}" for n in range(5)]
        for n, key in enumerate(keys):
            zotero.libraries["/users/0"] += [_parent(key, key), _pdf(f"PDF{n:05}", key, "p.pdf")]

        with patch("deep_zotero.zotero_api.KEYS_PER_REQUEST", 2):
            assert set(self._items(locked_db, zotero)) == set(keys)

    def test_group_library_items_are_read(self, locked_db, zotero):
        zotero.libraries["/groups/42"] = [
            _parent("GROUP001", "Shared"), _pdf("PDF00001", "GROUP001", "p.pdf")
        ]

        assert set(self._items(locked_db, zotero)) == {"GROUP001"}

    def test_only_items_with_stored_pdfs_are_sources(self, locked_db, zotero):
        loose = _pdf("LOOSE001", "", "loose.pdf")
        del loose["data"]["parentItem"]
        zotero.libraries["/users/0"] = [
            loose,
            _parent("NOTE0001", "Note", "note"),
            _parent("NOPDF001", "No attachment"),
            _parent("WEB00001", "Snapshot"),
            _pdf("HTML0001", "WEB00001", "page.html", contentType="text/html"),
        ]

        assert self._items(locked_db, zotero) == {}


def test_both_routes_choose_the_oldest_pdf(mock_zotero_db, zotero):
    """Choose by date added, even when the older PDF has the later itemID."""
    data_dir = mock_zotero_db.parent
    conn = sqlite3.connect(mock_zotero_db)
    conn.execute("UPDATE items SET dateAdded = '2024-02-02 00:00:00' WHERE itemID = 101")
    conn.execute(
        "INSERT INTO items (itemID, itemTypeID, key, dateAdded) "
        "VALUES (103, 7, 'ATT00003', '2024-01-01 00:00:00')"
    )
    conn.execute(
        "INSERT INTO itemAttachments VALUES (103, 1, 'storage:old.pdf', 'application/pdf', 0)"
    )
    conn.commit()
    zotero.libraries["/users/0"] = [
        _parent("ABC12345", "Heart Rate Paper"),
        _pdf("ATT00001", "ABC12345", "test1.pdf", "2024-02-02T00:00:00Z"),
        _pdf("ATT00003", "ABC12345", "old.pdf", "2024-01-01T00:00:00Z"),
    ]
    _store_pdf(data_dir, "ATT00001", "test1.pdf")
    oldest = _store_pdf(data_dir, "ATT00003", "old.pdf")
    client = ZoteroClient(data_dir, zotero.url)

    from_file = client.get_item("ABC12345")
    conn.execute("BEGIN EXCLUSIVE")
    (data_dir / "zotero.sqlite-wal").touch()
    from_api = client.get_item("ABC12345")
    conn.close()

    assert zotero.requests
    assert from_file.pdf_path == from_api.pdf_path == oldest


def test_trashed_pdf_is_not_used(mock_zotero_db):
    conn = sqlite3.connect(mock_zotero_db)
    conn.execute("INSERT INTO deletedItems VALUES (101)")
    conn.commit()
    conn.close()

    assert ZoteroClient(mock_zotero_db.parent).get_item("ABC12345") is None


class TestIndexMessage:
    @pytest.fixture
    def indexer(self, mock_config, mock_zotero_db):
        indexer = Indexer.__new__(Indexer)
        indexer.config = mock_config
        indexer.zotero = ZoteroClient(mock_zotero_db.parent)
        indexer.store = MagicMock()
        indexer.store.get_indexed_doc_ids.return_value = {"ABC12345"}
        indexer._vision_api = None
        indexer.journal_ranker = MagicMock()
        indexer._empty_docs_path = mock_config.chroma_db_path / "empty_docs.json"
        indexer._config_hash_path = mock_config.chroma_db_path / "config_hash.txt"
        indexer._needs_reindex = lambda item: (False, "current")
        _store_pdf(mock_zotero_db.parent, "ATT00001", "test1.pdf")
        stats = {"total_documents": 0, "total_chunks": 0}
        with patch("deep_zotero.indexer.refresh_index_stats", return_value=stats):
            yield indexer

    def test_only_unmatched_keys_are_named(self, indexer):
        message = indexer.index_all(item_key=["ABC12345", "MISSING1"])["message"]

        assert "MISSING1" in message
        assert "ABC12345" not in message

    def test_unmatched_title_is_named(self, indexer):
        assert "no such paper" in indexer.index_all(title_pattern="no such paper")["message"]

    def test_matched_filters_give_no_message(self, indexer):
        assert indexer.index_all(item_key="ABC12345", title_pattern="heart")["message"] is None
