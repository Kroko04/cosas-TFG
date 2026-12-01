import fnmatch
import json
import os
from pathlib import Path

CONFIG_PATH = Path(os.getenv("RAG_CONFIG_PATH", "config/rag_config.json"))


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_profile(filename: str, config: dict | None = None) -> tuple[str, dict]:
    cfg = config or load_config()
    name_lower = filename.lower()
    profile_name = cfg.get("default_profile", "generic")

    for rule in cfg.get("file_rules", []):
        if fnmatch.fnmatch(name_lower, rule["pattern"].lower()):
            profile_name = rule["profile"]
            break

    profiles = cfg.get("profiles", {})
    if profile_name not in profiles:
        raise KeyError(f"Perfil '{profile_name}' no definido en {CONFIG_PATH}.")
    return profile_name, profiles[profile_name]