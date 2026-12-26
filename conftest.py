"""Pytest configuration.

Its mere presence at the project root puts that root on ``sys.path`` (pytest's
default prepend import mode), so the test modules can ``import src.*``.
"""

import os

# The test client presents itself as "testserver"; read when the application
# is assembled (see server.security).
os.environ.setdefault("CF_ALLOWED_HOSTS", "testserver")
