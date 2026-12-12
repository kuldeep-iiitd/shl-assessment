from ..config import DEFAULT_ENGINE


def get_engine(name: str | None = None):
    name = name or DEFAULT_ENGINE
    if name == "full":
        from . import full_context as eng
    elif name == "hybrid":
        from . import hybrid as eng
    else:
        raise ValueError(f"unknown engine {name}")
    return eng
