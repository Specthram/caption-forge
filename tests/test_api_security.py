"""The browser-facing guards: static files, host/origin, token masking."""

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from server import main
from src import settings

FOREIGN = "http://evil.example"


@pytest.fixture(name="client")
def _client(store_db):  # pylint: disable=unused-argument
    """Return a client over a fresh database."""
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture(name="bundle")
def _bundle(monkeypatch, tmp_path):
    """Install a throwaway bundle beside a file it must never serve."""
    dist = tmp_path / "web" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("index", encoding="utf-8")
    (dist / "icon.svg").write_text("icon", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    monkeypatch.setattr(main, "WEB_DIST", dist)
    return dist


class TestBundleFile:
    """Only the files of the built bundle are reachable by path."""

    def test_an_asset_is_served(self, bundle):
        """A file of the bundle resolves to itself."""
        # pylint: disable-next=protected-access
        assert main._bundle_file("icon.svg") == bundle / "icon.svg"

    def test_nothing_outside_the_bundle_is(self, bundle):
        """Parent segments, absolute and network paths are refused."""
        secret = bundle.parents[1] / "secret.txt"
        assert secret.is_file()
        for path in (
            "../../secret.txt",
            "..\\..\\secret.txt",
            str(secret),
            "//host/share/secret.txt",
            "",
        ):
            # pylint: disable-next=protected-access
            assert main._bundle_file(path) is None, path


class TestLocalOnly:
    """Foreign pages cannot reach the API."""

    ROUTE = "/api/libraries/lookalike/reset-dismissed"

    def test_local_requests_pass(self, client):
        """No origin (curl) and the Vite dev server are both accepted."""
        assert client.post(self.ROUTE).status_code == 200
        headers = {"Origin": "http://localhost:5173"}
        assert client.post(self.ROUTE, headers=headers).status_code == 200

    @pytest.mark.parametrize("origin", [FOREIGN, "null"])
    def test_a_foreign_origin_is_refused(self, client, origin):
        """A cross-site request is answered 403 before any route."""
        response = client.post(self.ROUTE, headers={"Origin": origin})
        assert response.status_code == 403

    def test_a_foreign_host_is_refused(self, client):
        """A DNS name rebound to the loopback interface is not served."""
        headers = {"Host": "evil.example:7776"}
        assert client.get("/api/health", headers=headers).status_code == 403

    def test_a_foreign_socket_is_refused(self, client):
        """The job stream is guarded like the routes."""
        with client.websocket_connect("/ws/jobs") as socket:
            assert socket.receive_json()["kind"] == "snapshot"
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                "/ws/jobs", headers={"Origin": FOREIGN}
            ):
                pass


class TestTokenMask:
    """The Hugging Face token is written, never read back."""

    @pytest.fixture(autouse=True)
    def _no_export(self, monkeypatch):
        """Keep the fake token out of the process environment."""
        monkeypatch.setattr(settings, "apply_hf_token", lambda: None)

    def _save(self, client, token):
        """Save the settings page with one value in the token field."""
        values = client.get("/api/settings").json()
        values["hf_token"] = token
        response = client.post("/api/settings", json={"settings": values})
        assert response.status_code == 200

    def test_it_is_masked_and_survives_a_save(self, client):
        """An untouched field keeps the stored token."""
        assert client.get("/api/settings").json()["hf_token"] == ""
        self._save(client, "hf_secret")
        shown = client.get("/api/settings").json()["hf_token"]
        assert shown and "secret" not in shown
        self._save(client, shown)
        assert settings.get_hf_token() == "hf_secret"

    def test_it_can_be_replaced_and_cleared(self, client):
        """Typing after the mask replaces the token, emptying clears it."""
        self._save(client, "hf_old")
        shown = client.get("/api/settings").json()["hf_token"]
        self._save(client, shown + "hf_new")
        assert settings.get_hf_token() == "hf_new"
        self._save(client, "")
        assert settings.get_hf_token() == ""
