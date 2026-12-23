"""Runtime backend selection for CrisperWhisper.

CrisperWhisper supports two backends:
- ct2 (CTranslate2 fork): fast (3.9x), speculative decoding, but Linux x86_64 only
- transformers (HuggingFace): portable, works on Windows, slower

On Windows we MUST use transformers (ct2 wheels are Linux-only).
This module selects the backend automatically.

V2.3 (CrisperWhisper-Engine): the ct2 backend uses a CrisperWhisper-specific
fork of CTranslate2 (``ctranslate2_crisperwhisper``) that is NOT compatible
with the upstream ``faster_whisper`` package — both ship a ``ctranslate2``
namespace and importing them together causes a symbol clash. When we detect
that ``faster_whisper`` is also installed we silently fall back to the
transformers backend to avoid the conflict at runtime.
"""
from __future__ import annotations

import platform
import logging

logger = logging.getLogger(__name__)


def select_backend(requested: str = "auto") -> str:
    """Select the CrisperWhisper backend.

    Args:
        requested: "auto", "ct2", or "transformers"

    Returns:
        The backend to use: "ct2" or "transformers"
    """
    system = platform.system()

    if requested == "ct2":
        if system != "Linux":
            logger.warning(
                "CrisperWhisper: ct2 backend requested but system is %s. "
                "ct2 GPU wheels are Linux x86_64 only. Falling back to transformers.",
                system,
            )
            return "transformers"
        return "ct2"

    if requested == "transformers":
        return "transformers"

    # auto: prefer ct2 on Linux, transformers elsewhere
    if system == "Linux":
        # Check if the ct2 fork is installed (not upstream ctranslate2)
        try:
            import importlib
            importlib.import_module("ctranslate2_crisperwhisper")
            # Also verify faster-whisper is NOT installed (conflict)
            try:
                importlib.import_module("faster_whisper")
                logger.warning(
                    "CrisperWhisper: faster-whisper is installed alongside the ct2 "
                    "fork — this causes a conflict. Using transformers backend."
                )
                return "transformers"
            except ImportError:
                pass
            return "ct2"
        except ImportError:
            logger.info(
                "CrisperWhisper: ct2 fork not installed, using transformers backend."
            )
            return "transformers"

    # Windows, macOS, etc.
    return "transformers"


def is_crisperwhisper_installed() -> bool:
    """Check if the crisperwhisper package is installed."""
    try:
        import crisperwhisper  # noqa: F401
        return True
    except ImportError:
        return False
