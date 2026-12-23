"""JSON files that survive a crash during saving and a damaged file."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def load_json(path: Path, default: Any) -> Any:
    """Read `path`. A damaged file is set aside, never silently overwritten."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except ValueError as e:
        backup = path.with_name(f"{path.stem}.damaged-{int(time.time())}{path.suffix}")
        os.replace(path, backup)
        logger.error("%s is damaged (%s); kept as %s", path, e, backup)
        return default


def save_json(path: Path, data: Any, indent: int | None = 2) -> None:
    """Write to a temporary file first, then replace `path` in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
