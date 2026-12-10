"""Re-export canonical preprocessing helpers from backend.app.preprocessing."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.preprocessing import (  # noqa: E402, F401
    dir_size_bytes,
    image_pixel_sha256,
    normalize_handwriting_image,
    normalize_signature_image,
    sha256_bytes,
)
