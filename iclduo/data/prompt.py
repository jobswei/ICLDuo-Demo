from pathlib import Path
import torch

_PROMPT_EMBEDDING_SUFFIXES = {'.pt', '.pth', '.bin', '.ckpt', '.safetensors'}


def looks_like_path(value,
                    *,
                    known_suffixes: set[str] | None = None,
                    allow_bare_filename: bool = True) -> bool:
    if isinstance(value, Path):
        return True
    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text or any((ch in text for ch in '\r\n\t')):
        return False
    if text.startswith('file://'):
        text = text[len('file://'):]
    windows_drive = len(text) >= 3 and text[1] == ':' and (text[2] in '\\/')
    obvious_prefix = text.startswith(('/', './', '../', '~/', '.\\', '..\\', '\\\\'))
    has_path_sep = '/' in text or '\\' in text
    if windows_drive or obvious_prefix or has_path_sep:
        return True
    if not known_suffixes:
        return False
    suffix = Path(text).suffix.lower()
    if suffix not in known_suffixes:
        return False
    if allow_bare_filename:
        return ' ' not in text
    return False


def coerce_path_if_like_path(value,
                             *,
                             known_suffixes: set[str] | None = None,
                             allow_bare_filename: bool = True) -> Path | None:
    if isinstance(value, Path):
        return value.expanduser()
    if not looks_like_path(value,
                           known_suffixes=known_suffixes,
                           allow_bare_filename=allow_bare_filename):
        return None
    text = value.strip()
    if text.startswith('file://'):
        text = text[len('file://'):]
    return Path(text).expanduser()


def load_prompt_embedding(prompt: str | Path | None) -> torch.Tensor | str | None:
    if prompt is None:
        return None
    if isinstance(prompt, Path):
        return torch.load(prompt, map_location='cpu', weights_only=False)
    if len(prompt) > 4096:
        return prompt
    prompt_path = coerce_path_if_like_path(prompt,
                                           known_suffixes=_PROMPT_EMBEDDING_SUFFIXES,
                                           allow_bare_filename=True)
    if prompt_path is None:
        return prompt
    try:
        path_exists = prompt_path.is_file()
    except OSError:
        return prompt
    if not path_exists:
        return prompt
    return torch.load(prompt_path, map_location='cpu', weights_only=False)
