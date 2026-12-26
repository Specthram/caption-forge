"""Browser-facing guard: which hosts and origins may reach the API.

The server binds to the loopback interface, but a page opened in the user's
browser can still reach it: a cross-site ``POST`` needs no permission to be
*sent*, and a DNS name rebound to ``127.0.0.1`` makes a foreign page
same-origin. :class:`LocalOnlyMiddleware` closes both doors by checking the
``Host`` and ``Origin`` headers of every request and WebSocket handshake.

``CF_ALLOWED_HOSTS`` (comma-separated host names) extends the loopback names
for a setup that serves the app under another one.
"""

import os
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def allowed_hosts() -> frozenset:
    """Return the accepted host names: loopback plus ``CF_ALLOWED_HOSTS``."""
    extra = os.environ.get("CF_ALLOWED_HOSTS", "")
    names = (name.strip().lower() for name in extra.split(","))
    return _LOOPBACK_HOSTS | {name for name in names if name}


def _hostname(url: str) -> str:
    """Return the lowercased host name of a URL, or "" when unreadable."""
    try:
        return urlsplit(url).hostname or ""
    except ValueError:
        return ""


class LocalOnlyMiddleware:  # pylint: disable=too-few-public-methods
    """Refuse requests whose ``Host`` or ``Origin`` is not a local one.

    An absent ``Origin`` is accepted: browsers send it on every cross-site
    request able to change something, and scripts such as curl never do.
    """

    def __init__(self, app) -> None:
        """Wrap ``app`` and freeze the accepted host names."""
        self._app = app
        self._hosts = allowed_hosts()

    def _is_allowed(self, headers: Headers) -> bool:
        """Return whether both headers name an accepted host."""
        if _hostname(f"//{headers.get('host', '')}") not in self._hosts:
            return False
        origin = headers.get("origin")
        return origin is None or _hostname(origin) in self._hosts

    async def __call__(self, scope, receive, send) -> None:
        """Serve the request, or answer 403 / close the handshake."""
        if scope["type"] not in {"http", "websocket"} or self._is_allowed(
            Headers(scope=scope)
        ):
            await self._app(scope, receive, send)
        elif scope["type"] == "websocket":
            # Closing before accepting makes the server answer 403.
            await send({"type": "websocket.close", "code": 1008})
        else:
            response = PlainTextResponse("forbidden origin", status_code=403)
            await response(scope, receive, send)
