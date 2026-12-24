from fastapi.testclient import TestClient

from web import app


def test_browser_must_recheck_page_files():
    client = TestClient(app)
    for path in ("/", "/ai.js", "/model/waste.json"):
        first = client.get(path)
        assert first.status_code == 200
        assert first.headers["cache-control"] == "no-cache"
        again = client.get(path, headers={"If-None-Match": first.headers["etag"]})
        assert again.status_code == 304
        assert again.headers["cache-control"] == "no-cache"
