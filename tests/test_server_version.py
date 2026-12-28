"""The version the server advertises over MCP."""
from deep_zotero import __version__
from deep_zotero.server import mcp


def test_server_advertises_the_package_version():
    assert mcp.version == __version__
