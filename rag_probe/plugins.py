"""Only load trusted files. Plugin code runs with the caller's privileges."""
import importlib.util
from pathlib import Path
import sys
from uuid import uuid4

from .models import PluginError


def load_plugin(spec: str, expected_base: type, options: dict | None = None,
                *, base_dir: str | Path | None = None):
    name = "_rag_probe_" + uuid4().hex
    try:
        filename, attr = spec.rsplit(":", 1)
        path = (Path(base_dir or ".") / filename).resolve()
        if not attr.isidentifier() or path.suffix != ".py" or not path.is_file():
            raise ValueError("expected existing file.py:ClassName")
        info = importlib.util.spec_from_file_location(name, path)
        if info is None or info.loader is None:
            raise ImportError(f"no loader for {path}")
        module = importlib.util.module_from_spec(info)
        sys.modules[name] = module
        info.loader.exec_module(module)
        cls = getattr(module, attr)
        if not isinstance(cls, type) or cls is expected_base or not issubclass(cls, expected_base):
            raise TypeError(f"expected strict subclass of {expected_base.__name__}")
        return cls(options or {})
    except (Exception, SystemExit) as exc:
        sys.modules.pop(name, None)
        raise PluginError(f"Cannot load plugin {spec!r}: {exc}") from exc
