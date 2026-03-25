"""
    This file is part of ComfyUI.
    Copyright (C) 2024 Comfy

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

import comfy.model_management


def get_available_devices() -> list[torch.device]:
    """Return list of GPU devices available for model parallelism."""
    from comfy.cli_args import args

    if args.gpu_devices is not None:
        indices = [int(x.strip()) for x in args.gpu_devices.split(",")]
        return [torch.device("cuda", idx) for idx in indices]

    count = torch.cuda.device_count()
    if count <= 1:
        return [comfy.model_management.get_torch_device()]

    return [torch.device("cuda", i) for i in range(count)]


def _module_size(module: torch.nn.Module) -> int:
    """Calculate memory size of a module's parameters and buffers."""
    total = 0
    for p in module.parameters(recurse=False):
        total += p.nelement() * p.element_size()
    for b in module.buffers(recurse=False):
        total += b.nelement() * b.element_size()
    return total


def _module_total_size(module: torch.nn.Module) -> int:
    """Calculate total memory size of a module including all children."""
    total = 0
    for p in module.parameters():
        total += p.nelement() * p.element_size()
    for b in module.buffers():
        total += b.nelement() * b.element_size()
    return total


def _split_sequential_blocks(block_names: list[str], devices: list[torch.device]) -> dict[str, torch.device]:
    """Evenly distribute a list of block name prefixes across devices."""
    device_map = {}
    n = len(block_names)
    d = len(devices)
    for i, name in enumerate(block_names):
        dev_idx = min(i * d // n, d - 1)
        device_map[name] = devices[dev_idx]
    return device_map


def _generate_unet_device_map(model: torch.nn.Module, devices: list[torch.device]) -> dict[str, torch.device]:
    """Generate device map for UNet with mirror-paired skip connections.

    input_blocks[i] and output_blocks[N-1-i] go to the same device,
    ensuring skip connection tensors are always on the same GPU.
    """
    device_map = {}
    n_input = len(model.input_blocks)
    n_output = len(model.output_blocks)
    d = len(devices)

    # Pair input_blocks[i] with output_blocks[n_output - 1 - i]
    for i in range(n_input):
        dev_idx = min(i * d // n_input, d - 1)
        device_map[f"input_blocks.{i}"] = devices[dev_idx]
        mirror_idx = n_output - 1 - i
        if 0 <= mirror_idx < n_output:
            device_map[f"output_blocks.{mirror_idx}"] = devices[dev_idx]

    # Assign any remaining output_blocks (when n_output > n_input)
    for i in range(n_output):
        key = f"output_blocks.{i}"
        if key not in device_map:
            device_map[key] = devices[-1]

    # middle_block goes to the device of the last input block
    last_input_dev_idx = min((n_input - 1) * d // n_input, d - 1)
    device_map["middle_block"] = devices[last_input_dev_idx]

    return device_map


def _generate_flux_device_map(model: torch.nn.Module, devices: list[torch.device]) -> dict[str, torch.device]:
    """Generate device map for Flux models (double_blocks + single_blocks)."""
    block_names = []
    for i in range(len(model.double_blocks)):
        block_names.append(f"double_blocks.{i}")
    for i in range(len(model.single_blocks)):
        block_names.append(f"single_blocks.{i}")
    return _split_sequential_blocks(block_names, devices)


def _generate_mmdit_device_map(model: torch.nn.Module, devices: list[torch.device]) -> dict[str, torch.device]:
    """Generate device map for MMDiT models (joint_blocks)."""
    block_names = [f"joint_blocks.{i}" for i in range(len(model.joint_blocks))]
    return _split_sequential_blocks(block_names, devices)


def _generate_generic_device_map(model: torch.nn.Module, devices: list[torch.device]) -> dict[str, torch.device]:
    """Fallback: memory-weighted sequential assignment for unknown architectures."""
    device_map = {}
    modules_with_size = []

    for name, mod in model.named_children():
        size = _module_total_size(mod)
        modules_with_size.append((name, size))

    total_size = sum(s for _, s in modules_with_size)
    if total_size == 0:
        return device_map

    cumulative = 0
    d = len(devices)
    for name, size in modules_with_size:
        dev_idx = min(int(cumulative * d / total_size), d - 1)
        device_map[name] = devices[dev_idx]
        cumulative += size

    return device_map


def generate_device_map(model: torch.nn.Module, devices: list[torch.device]) -> dict[str, torch.device]:
    """Generate a device map for splitting model layers across multiple GPUs.

    Architecture-aware: detects UNet, Flux, and MMDiT patterns.
    Returns dict mapping module name prefixes to target devices.
    """
    if len(devices) <= 1:
        return {}

    device_map = {}

    # Detect architecture and generate block assignments
    if hasattr(model, "input_blocks") and hasattr(model, "output_blocks"):
        logging.info("Model parallelism: detected UNet architecture")
        device_map = _generate_unet_device_map(model, devices)
    elif hasattr(model, "double_blocks") and hasattr(model, "single_blocks"):
        logging.info("Model parallelism: detected Flux architecture")
        device_map = _generate_flux_device_map(model, devices)
    elif hasattr(model, "joint_blocks"):
        logging.info("Model parallelism: detected MMDiT architecture")
        device_map = _generate_mmdit_device_map(model, devices)
    else:
        logging.info("Model parallelism: using generic layer splitting")
        device_map = _generate_generic_device_map(model, devices)

    # All non-assigned top-level modules (embeddings, final layers, etc.) go to device 0
    for name, _ in model.named_children():
        if name not in device_map and not any(k.startswith(name + ".") for k in device_map):
            device_map[name] = devices[0]

    # Log the distribution
    dev_counts = {}
    for dev in device_map.values():
        dev_counts[str(dev)] = dev_counts.get(str(dev), 0) + 1
    logging.info("Model parallelism device distribution: {}".format(
        ", ".join(f"{k}: {v} modules" for k, v in dev_counts.items())
    ))

    return device_map


def get_device_for_module(device_map: dict[str, torch.device], module_name: str) -> Optional[torch.device]:
    """Look up the target device for a module name, walking up the prefix hierarchy."""
    if not device_map:
        return None

    # Exact match
    if module_name in device_map:
        return device_map[module_name]

    # Walk up the prefix hierarchy: "a.b.c" -> "a.b" -> "a"
    parts = module_name.split(".")
    for i in range(len(parts) - 1, 0, -1):
        prefix = ".".join(parts[:i])
        if prefix in device_map:
            return device_map[prefix]

    return None


def _move_to_device(obj, device: torch.device):
    """Recursively move tensors in a nested structure to a device."""
    if isinstance(obj, torch.Tensor):
        if obj.device != device:
            return obj.to(device, non_blocking=True)
        return obj
    elif isinstance(obj, (tuple, list)):
        moved = [_move_to_device(item, device) for item in obj]
        return type(obj)(moved)
    elif isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    return obj


def _make_device_transfer_hook(target_device: torch.device):
    """Create a forward_pre_hook that moves inputs to the target device."""
    def hook(module, args, kwargs):
        new_args = _move_to_device(args, target_device)
        new_kwargs = _move_to_device(kwargs, target_device)
        return new_args, new_kwargs
    return hook


def install_activation_hooks(
    model: torch.nn.Module,
    device_map: dict[str, torch.device]
) -> list:
    """Install forward pre-hooks at device boundaries to transfer activation tensors.

    For each module whose assigned device differs from its parent's device,
    registers a hook that moves all input tensors to the module's target device.

    Returns list of hook handles for later cleanup.
    """
    if not device_map:
        return []

    hooks = []
    # Track the "previous" device to detect boundaries
    # We iterate in the order modules appear in the model
    prev_device = None

    for name, module in model.named_modules():
        target = get_device_for_module(device_map, name)
        if target is None:
            continue

        # Only install hooks at device boundaries (where device changes)
        # and only on direct children listed in device_map (not their sub-modules)
        if name in device_map and target != prev_device and prev_device is not None:
            hook = module.register_forward_pre_hook(
                _make_device_transfer_hook(target),
                with_kwargs=True
            )
            hooks.append(hook)
            logging.debug(f"Model parallelism: activation hook on '{name}' -> {target}")

        if name in device_map:
            prev_device = target

    logging.info(f"Model parallelism: installed {len(hooks)} activation transfer hooks")
    return hooks


def remove_activation_hooks(hooks: list):
    """Remove all activation transfer hooks."""
    for h in hooks:
        h.remove()
