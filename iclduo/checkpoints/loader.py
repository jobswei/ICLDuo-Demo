from __future__ import annotations

from contextlib import contextmanager
import glob
import importlib
from pathlib import Path

import torch
from loguru import logger

from .disk_map import DiskMap
from .files import hash_model_file
from .registry import MODEL_CONFIGS


@contextmanager
def skip_model_initialization(device=torch.device('meta')):

    def register_empty_parameter(module, name, param):
        old_register_parameter(module, name, param)
        if param is not None:
            param_cls = type(module._parameters[name])
            kwargs = module._parameters[name].__dict__
            kwargs['requires_grad'] = param.requires_grad
            module._parameters[name] = param_cls(module._parameters[name].to(device),
                                                 **kwargs)

    old_register_parameter = torch.nn.Module.register_parameter
    torch.nn.Module.register_parameter = register_empty_parameter
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = old_register_parameter


def _filter_state_dict_for_model(model, state_dict):
    model_state = model.state_dict()
    filtered_state = {}
    skipped_shape_keys = []
    unexpected_keys = []
    for key, value in state_dict.items():
        if key not in model_state:
            unexpected_keys.append(key)
            continue
        if model_state[key].shape != value.shape:
            skipped_shape_keys.append(key)
            continue
        filtered_state[key] = value
    missing_keys = [key for key in model_state.keys() if key not in filtered_state]
    return (filtered_state, missing_keys, skipped_shape_keys, unexpected_keys)


def _materialize_missing_meta_params(model, missing_keys, torch_dtype, device):
    for key in missing_keys:
        parts = key.split('.')
        module = model
        for part in parts[:-1]:
            module = getattr(module, part)
        param_name = parts[-1]
        param = getattr(module, param_name)
        if param.is_meta:
            new_param = torch.nn.Parameter(
                torch.empty(param.shape, dtype=torch_dtype, device=device))
            if 'weight' in param_name and new_param.dim() >= 2:
                torch.nn.init.xavier_uniform_(new_param)
            else:
                torch.nn.init.zeros_(new_param)
            setattr(module, param_name, new_param)


def load_model(model_class,
               path,
               config=None,
               torch_dtype=torch.bfloat16,
               device='cpu',
               state_dict_converter=None):
    config = {} if config is None else config
    with skip_model_initialization():
        model = model_class(**config)
    disk_map = DiskMap(path,
                       device,
                       torch_dtype=torch_dtype,
                       state_dict_converter=state_dict_converter)
    state_dict = {name: disk_map[name] for name in disk_map}
    filtered_state_dict, filtered_missing_keys, skipped_shape_keys, filtered_unexpected_keys = _filter_state_dict_for_model(
        model, state_dict)
    total_error_key_count = len(filtered_missing_keys) + len(
        filtered_unexpected_keys) + len(skipped_shape_keys)
    if total_error_key_count:
        logger.warning(f'Total error keys while loading model: {total_error_key_count}')
    if filtered_missing_keys:
        logger.warning(f'Missing keys: {len(filtered_missing_keys)}')
    if filtered_unexpected_keys:
        logger.warning(f'Unexpected keys: {len(filtered_unexpected_keys)}')
    if skipped_shape_keys:
        logger.warning(f'Shape mismatch keys: {len(skipped_shape_keys)}')
    load_result = model.load_state_dict(filtered_state_dict, assign=True, strict=False)
    _materialize_missing_meta_params(model, load_result.missing_keys, torch_dtype,
                                     device)
    model = model.to(dtype=torch_dtype, device=device)
    if hasattr(model, 'eval'):
        model = model.eval()
    return model


def resolve_class(name: str) -> type:
    module_name, class_name = name.rsplit('.', 1)
    return getattr(importlib.import_module(module_name), class_name)


def load_components(paths: list[Path], torch_dtype: torch.dtype,
                    device: str | torch.device) -> dict[str, torch.nn.Module]:
    models = {}
    for pattern_path in paths:
        matches = sorted((Path(path) for path in glob.glob(str(pattern_path))))
        if not matches:
            raise FileNotFoundError(pattern_path)
        model_path = matches if len(matches) > 1 else matches[0]
        model_hash = hash_model_file(model_path)
        specs = [spec for spec in MODEL_CONFIGS if spec['model_hash'] == model_hash]
        if not specs:
            raise ValueError(f'Unknown Wan checkpoint format: {pattern_path}')
        for spec in specs:
            converter = spec.get('state_dict_converter')
            models[spec['model_name']] = load_model(
                resolve_class(spec['model_class']),
                model_path,
                config=spec.get('extra_kwargs', {}),
                torch_dtype=torch_dtype,
                device=device,
                state_dict_converter=resolve_class(converter) if converter else None)
    return models
