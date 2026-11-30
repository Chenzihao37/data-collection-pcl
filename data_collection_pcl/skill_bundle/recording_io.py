"""Common data helpers for measured-recording renderers."""

import hashlib
import json

RESOLUTION = (960, 544)


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
