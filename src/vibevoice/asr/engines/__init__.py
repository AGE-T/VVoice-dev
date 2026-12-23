"""VibeVoice Studio — ASR Engine Modules

Importing this package registers all available ASR engines with the registry.
Each engine module calls AsrEngineRegistry.register() at import time.

V2.2 (ModularASR-Registry-Capabilities): the registration pattern is

    # asr/engines/<name>/__init__.py
    from ...registry import AsrEngineRegistry, AsrEngineFactory
    from .capabilities import <NAME>_CAPABILITIES
    from .engine import <Name>AsrEngine

    AsrEngineRegistry.register(AsrEngineFactory(
        engine_id="<name>",
        display_name="<Display Name>",
        factory=<Name>AsrEngine,
        capabilities=<NAME>_CAPABILITIES,
        ...
    ))

This ``asr/engines/__init__.py`` imports each engine package so registration
runs as soon as ``asr`` itself is imported (see ``asr/__init__.py``). Adding a
new engine = create its package + add an import line below.

V2.3 (CrisperWhisper-Engine): added the ``crisper_whisper`` import. The
crisper_whisper package imports gracefully — the ``crisperwhisper`` PyPI
package is loaded lazily inside ``initialize()``/``load()``, so this line
never fails even when the dependency isn't installed. Registration succeeds
and the engine shows up in the UI; attempting to actually use it raises a
clear ``EngineLoadError`` with install instructions.
"""
# Import engine packages to trigger registration.
# Each sub-package's __init__.py registers its engine.
from . import canary  # noqa: F401  (registers "canary")
from . import faster_whisper  # noqa: F401  (registers "faster_whisper")
from . import crisper_whisper  # noqa: F401  (registers "crisper_whisper")

__all__: list[str] = []
