"""Registers the Canary engine."""
from ...registry import AsrEngineFactory, AsrEngineRegistry
from .engine import CAPABILITIES, MODEL_ID, CanaryAsrEngine

AsrEngineRegistry.register(AsrEngineFactory(
    engine_id="canary", display_name="Canary 1B v2", factory=CanaryAsrEngine,
    capabilities=CAPABILITIES, default_model_id=MODEL_ID,
    description="25 European languages, word times.",
))
