"""Central configuration and official schema constants for Name That LLM."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
SUBMISSION_DIR = ROOT_DIR / "submission"
DASHBOARD_DATA_DIR = ROOT_DIR / "dashboard" / "public" / "data"

SEED = 42
N_FOLDS = 5

# Official 18 candidate LLMs sorted by AI Lab family for forensic confusion analysis
MODEL_FAMILIES: dict[str, list[str]] = {
    "OpenAI": [
        "gpt-5.5",
        "gpt-5.6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-6-astra",
    ],
    "Anthropic": [
        "claude-fable-5",
        "claude-opus-4-6",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
    ],
    "Google": [
        "gemini-3.1-pro-preview",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
    ],
    "ZAI": [
        "glm-5.3",
        "glm-5.3-flash",
    ],
    "Qwen": [
        "qwen3.8-max",
    ],
    "Moonshot": [
        "kimi-k3",
    ],
}

FAMILY_ORDERED_MODELS: list[str] = [
    model for models in MODEL_FAMILIES.values() for model in models
]

MODEL_TO_FAMILY: dict[str, str] = {
    model: family
    for family, models in MODEL_FAMILIES.items()
    for model in models
}

# Canonical alphabetical order matching sklearn LabelEncoder
OFFICIAL_MODELS: list[str] = sorted(FAMILY_ORDERED_MODELS)
MODEL_TO_IDX: dict[str, int] = {m: i for i, m in enumerate(OFFICIAL_MODELS)}
IDX_TO_MODEL: dict[int, str] = {i: m for i, m in enumerate(OFFICIAL_MODELS)}
NUM_CLASSES = len(OFFICIAL_MODELS)

assert NUM_CLASSES == 18, f"Expected 18 official models, got {NUM_CLASSES}"
