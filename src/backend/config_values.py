"""Small, dependency-free parsers for the platform and standalone workers."""
import os


def first_value(*names: str, default: str | None = None) -> str | None:
    """Names are ordered by precedence. Blank overrides inherit the next value."""
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return default


def env_str(name: str, default: str) -> str:
    return first_value(name, default=default)


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int, *fallbacks: str) -> int:
    for key in (name, *fallbacks):
        value = os.getenv(key)
        if value is not None:
            try:
                return int(value)
            except ValueError:
                continue
    return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default
