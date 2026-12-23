from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


_BASE_SCRIPT_PATH_KEYS = (
    "TRAIN_PATH",
    "VAL_PATH",
    "TEST_PATH",
)

_SOL_DIR_KEYS = (
    "TRAIN_SOL_DIR",
    "VAL_SOL_DIR",
    "TEST_SOL_DIR",
    "SOL_DIR",
)

_SOLPOOL_DIR_KEYS = (
    "TRAIN_SOLPOOL_DIR",
    "VAL_SOLPOOL_DIR",
    "TEST_SOLPOOL_DIR",
    "TRAIN_NEG_SOLPOOL_DIR",
    "VAL_NEG_SOLPOOL_DIR",
    "TEST_NEG_SOLPOOL_DIR",
)

_OPTIONAL_PATH_KEYS = ("CKPT_PATH",)


def ddim_checkpoint_path(task: str, root: str | Path = ".") -> str:
    """Prefer the DDIM layout and accept the original Hugging Face filenames."""
    name = task.lower()
    path = Path(f"ckpt/ddim/ddim_{name}.ckpt")
    original = Path(f"ckpt/diffusion/diffusion_{name}.ckpt")
    return str(original if not (Path(root) / path).is_file() and (Path(root) / original).is_file() else path)


def _format_script_name(context: Mapping[str, Any]) -> str:
    script = context.get("__file__")
    return str(script) if script else "current script"


def _expected_kind(name: str) -> str:
    if name == "CKPT_PATH":
        return "file"
    if name.endswith("_DIR"):
        return "dir"
    return "path"


def _check_path(path: Path, expected: str) -> str | None:
    if not path.exists():
        return "does not exist"
    if expected == "file" and not path.is_file():
        return "is not a file"
    if expected == "dir" and not path.is_dir():
        return "is not a directory"
    return None


def require_existing_path(
    path: str | Path | None,
    *,
    name: str = "path",
    expected: str = "path",
    script: str | None = None,
) -> Path | None:
    """Validate one required input path with a clear error message."""

    if path is None:
        return None
    checked = Path(path)
    error = _check_path(checked, expected)
    if error is not None:
        where = f" in {script}" if script else ""
        raise FileNotFoundError(
            f"Required input path{where} is invalid: {name}={checked} ({error})."
        )
    return checked


def require_existing_paths(
    paths: Mapping[str, str | Path | None] | Iterable[tuple[str, str | Path | None]],
    *,
    expected: str | Mapping[str, str] = "path",
    script: str | None = None,
) -> None:
    """Validate a collection of required input paths and report all failures."""

    items = paths.items() if isinstance(paths, Mapping) else paths
    errors: list[str] = []
    for name, raw_path in items:
        if raw_path is None:
            continue
        path = Path(raw_path)
        expected_kind = expected.get(name, "path") if isinstance(expected, Mapping) else expected
        error = _check_path(path, expected_kind)
        if error is not None:
            errors.append(f"{name}={path} ({error})")

    if errors:
        where = f" in {script}" if script else ""
        detail = "\n  - ".join(errors)
        raise FileNotFoundError(
            f"Required input path check failed{where}:\n  - {detail}\n"
            "Please generate the missing data/checkpoint or update the script path constants."
        )


def _script_path_keys(context: Mapping[str, Any]) -> Sequence[str]:
    keys: list[str] = list(_BASE_SCRIPT_PATH_KEYS)
    keys.extend(_SOL_DIR_KEYS)
    keys.extend(_SOLPOOL_DIR_KEYS)
    keys.extend(_OPTIONAL_PATH_KEYS)
    return keys


def require_script_paths(
    context: Mapping[str, Any],
    *,
    keys: Sequence[str] | None = None,
) -> None:
    """Validate common TRAIN/VAL/TEST/SOL/CKPT paths declared by scripts."""

    script = _format_script_name(context)
    path_keys = keys if keys is not None else _script_path_keys(context)
    paths = {
        key: context[key]
        for key in path_keys
        if key in context and context[key] is not None
    }
    expected = {key: _expected_kind(key) for key in paths}
    require_existing_paths(paths, expected=expected, script=script)
