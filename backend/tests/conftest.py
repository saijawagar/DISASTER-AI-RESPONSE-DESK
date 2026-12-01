"""Test-wide isolation.

The unit/integration fixtures create and drop tables. Point every test at a
throwaway SQLite database *before* the app modules import settings/engine so a
test run can never wipe the developer's ``disaster_dev.db`` (or a real
production database configured via ``DATABASE_URL``).
"""

import atexit
import os
import shutil
import tempfile

_TEST_DIR = tempfile.mkdtemp(prefix="disaster-tests-")
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(_TEST_DIR, 'test.db')}"
os.environ.setdefault("UPLOAD_DIR", os.path.join(_TEST_DIR, "uploads"))
os.environ.setdefault("OUTPUT_DIR", os.path.join(_TEST_DIR, "outputs"))


@atexit.register
def _cleanup_test_dir() -> None:
    shutil.rmtree(_TEST_DIR, ignore_errors=True)
