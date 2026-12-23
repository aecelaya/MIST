"""Registry for segmentation loss functions in MIST."""

import difflib
import inspect
from collections.abc import Callable, Collection, Mapping
from typing import Any

from mist.loss_functions.base import SegmentationLoss

LOSS_REGISTRY: dict[str, Callable[..., SegmentationLoss]] = {}

# Losses that were removed, with the message shown when a config names one.
REMOVED_LOSSES: dict[str, str] = {
    "gsl": (
        "The generalized surface loss (gsl) was removed; use 'dwce' "
        "(distance-weighted cross-entropy) instead. It uses the same DTMs."
    ),
}


def register_loss(name: str):
    """Decorator to register a loss function class.

    Automatically normalizes the name to lowercase to avoid config case errors.

    Args:
        name: String identifier for the loss (i.e., "dice", "dwce").

    Usage:
        @register_loss("dice")
        class DiceLoss(SegmentationLoss): ...
    """

    def decorator(cls: type[SegmentationLoss]) -> type[SegmentationLoss]:
        # Normalize to lowercase for robustness
        normalized_name = name.lower()

        if normalized_name in LOSS_REGISTRY:
            raise ValueError(f"Loss '{normalized_name}' is already registered.")

        LOSS_REGISTRY[normalized_name] = cls
        return cls

    return decorator


def get_loss(name: str) -> Callable[..., SegmentationLoss]:
    """Retrieve a registered loss function by name.

    Args:
        name: The string name of the registered loss (case-insensitive).

    Returns:
        A callable class or factory function that returns a loss module.

    Raises:
        ValueError: If the loss is not registered.
    """
    normalized_name = name.lower()

    if normalized_name in REMOVED_LOSSES:
        raise ValueError(REMOVED_LOSSES[normalized_name])
    if normalized_name not in LOSS_REGISTRY:
        raise ValueError(f"Loss '{name}' is not registered. Available: {list_registered_losses()}")
    return LOSS_REGISTRY[normalized_name]


def list_registered_losses() -> list[str]:
    """List all registered loss function names."""
    return sorted(LOSS_REGISTRY.keys())


def loss_param_names(loss_cls: Callable[..., Any]) -> frozenset[str]:
    """Names a loss accepts as keyword arguments at construction.

    Collects the named parameters of every ``__init__`` along the class
    hierarchy, since MIST's losses pass extra keyword arguments up to their
    parents. ``*args`` and ``**kwargs`` themselves don't count.

    Args:
        loss_cls: A loss class, or any callable that builds a loss.

    Returns:
        The accepted keyword names.
    """
    named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    functions = (
        [klass.__dict__["__init__"] for klass in loss_cls.__mro__ if "__init__" in klass.__dict__]
        if inspect.isclass(loss_cls)
        else [loss_cls]
    )
    names: set[str] = set()
    for function in functions:
        try:
            parameters = inspect.signature(function).parameters.values()
        except (TypeError, ValueError):  # builtins without a signature
            continue
        names.update(p.name for p in parameters if p.kind in named and p.name != "self")
    return frozenset(names)


def check_loss_params(
    loss_name: str,
    loss_cls: Callable[..., Any],
    params: Any,
    reserved: Collection[str] = (),
) -> None:
    """Check training.loss.params against what the loss accepts.

    Most losses accept ``**kwargs``, so a misspelled parameter would otherwise
    be ignored without a word.

    Args:
        loss_name: The loss name from the config, for messages.
        loss_cls: The loss class (from get_loss).
        params: The value of training.loss.params.
        reserved: Names MIST sets itself and the config may not.

    Raises:
        ValueError: If params is not a mapping, sets a reserved name, or names a
            parameter the loss doesn't accept.
    """
    if not isinstance(params, Mapping):
        raise ValueError(
            f"training.loss.params must be an object of keyword arguments, got "
            f"{type(params).__name__}."
        )
    taken = sorted(set(params) & set(reserved))
    if taken:
        raise ValueError(
            f"training.loss.params can't set {taken}: MIST sets "
            f"{'it' if len(taken) == 1 else 'them'} from the config."
        )
    accepted = loss_param_names(loss_cls)
    unknown = sorted(set(params) - accepted)
    if unknown:
        hints = []
        for key in unknown:
            close = difflib.get_close_matches(key, accepted, n=1)
            hints.append(f"'{key}'" + (f" (did you mean '{close[0]}'?)" if close else ""))
        raise ValueError(
            f"training.loss.params has {', '.join(hints)}, which loss '{loss_name}' "
            f"doesn't accept. Accepted: {sorted(accepted - set(reserved))}."
        )
