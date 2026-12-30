"""Model registry for managing architecture creation in MIST."""

from collections.abc import Callable, Mapping

from mist.models.base_model import MISTModel

# Dictionary mapping model names to builder functions.
MODEL_REGISTRY: dict[str, Callable] = {}

# Names that build the same network as another registered name, so checkpoints
# and configs written under either are interchangeable.
_ARCHITECTURE_ALIASES = {"nnunet": "nnunet-res", "nnunet-pocket": "nnunet-res-pocket"}


def get_deep_supervision(model_params: dict) -> bool:
    """Read the optional model flag, preserving deep supervision by default."""
    enabled = model_params.get("use_deep_supervision", True)
    if not isinstance(enabled, bool):
        raise ValueError("model.params.use_deep_supervision must be true or false.")
    return enabled


def canonical_architecture(name: str) -> str:
    """Return the name to use when comparing architectures.

    Args:
        name: A registered model name.

    Returns:
        The name it's an alias of, or the name itself if it isn't an alias.
    """
    return _ARCHITECTURE_ALIASES.get(name, name)


def register_model(name: str) -> Callable:
    """
    Decorator to register a model-building function.

    Args:
        name: A unique string identifier for the model (e.g., "nnunet").

    Returns:
        The original function, unmodified.
    """

    def decorator(fn: Callable) -> Callable:
        if name in MODEL_REGISTRY:
            raise ValueError(f"Model '{name}' is already registered.")
        MODEL_REGISTRY[name] = fn
        return fn

    return decorator


def get_model_from_registry(model_name: str, **kwargs):
    """
    Construct a model from the registry.

    Args:
        model_name: Registered name of the model.
        **kwargs: Keyword arguments passed to the model-building function.
            network_spatial_order is "xyz" (default) or "zyx". Spatial
            configuration is supplied in MIST's native XYZ order.

    Returns:
        Instantiated PyTorch model.

    Raises:
        ValueError: If the model name is not registered.
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Model '{model_name}' is not registered.\n"
            f"Available models: {sorted(MODEL_REGISTRY.keys())}"
        )
    if "use_deep_supervision" in kwargs:
        get_deep_supervision(kwargs)
    spatial_order = kwargs.pop("network_spatial_order", "xyz")
    if not isinstance(spatial_order, str) or spatial_order not in ("xyz", "zyx"):
        raise ValueError('model.params.network_spatial_order must be "xyz" or "zyx".')
    original_patch_size = None
    if spatial_order == "zyx":
        for key in ("patch_size", "target_spacing"):
            value = kwargs.get(key)
            if value is not None:
                if (
                    isinstance(value, (str, bytes, Mapping))
                    or not hasattr(value, "__len__")
                    or not hasattr(value, "__getitem__")
                    or len(value) != 3
                ):
                    raise ValueError(f"{key} must have three XYZ values for ZYX network order.")
                if key == "patch_size":
                    original_patch_size = list(value)
                kwargs[key] = list(reversed(value))
    try:
        model = MODEL_REGISTRY[model_name](**kwargs)
    except ValueError as err:
        if (
            spatial_order == "zyx"
            and original_patch_size is not None
            and "patch" in str(err).lower()
        ):
            raise ValueError(
                f"{err} (Internal ZYX order; config patch_size is XYZ {original_patch_size}.)"
            ) from err
        raise
    if isinstance(model, MISTModel):
        if spatial_order == "zyx" and type(model).forward is not MISTModel.forward:
            raise ValueError(
                f"Model '{model_name}' must implement MISTModel.forward_network() "
                "to support ZYX network order."
            )
        model.network_spatial_order = spatial_order
    elif spatial_order == "zyx":
        raise ValueError(
            f"Model '{model_name}' must inherit MISTModel to support ZYX network order."
        )
    return model


def list_registered_models() -> list[str]:
    """
    List all available registered models.

    Returns:
        A sorted list of registered model names.
    """
    return sorted(MODEL_REGISTRY.keys())
