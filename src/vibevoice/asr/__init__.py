"""VibeVoice Studio — ASR subsystem.

This package contains the pluggable ASR engine registry and engine
implementations. The legacy ``adapters/`` subpackage (legacy ``AsrAdapter``
implementations) is kept as dead code — see the worklog
(V2-FasterWhisper-Complete-MOSS-Removed) for context.

V2.2 (ModularASR-Registry-Capabilities): a new ``engines/`` subpackage hosts
the first-class ASR engines. Importing ``vibevoice.asr`` triggers
``asr/engines/__init__.py``, which in turn imports each engine package so they
self-register with ``AsrEngineRegistry``. This must happen before
``EnginePool`` is first used (the EnginePool's ``get_asr()`` lazily imports the
registry to construct the requested engine).
"""

# Import the engines package to trigger ASR engine registration.
# This must happen before EnginePool is first used. Each engine package under
# asr/engines/<name>/__init__.py calls AsrEngineRegistry.register(...) at
# import time, so importing this package (or anything under it, e.g.
# ``from vibevoice.asr.registry import AsrEngineRegistry``) populates the
# registry automatically.
from . import engines  # noqa: F401

__all__: list[str] = []
