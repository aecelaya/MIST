"""Base class for all MIST model wrappers."""

from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any

from torch import Tensor, nn


class MISTModel(nn.Module, ABC):
    """Abstract base class for all MIST model wrappers.

    All MIST model wrappers must inherit from this class and implement
    get_encoder_state_dict(). This interface is the contract between MIST
    training and encoder-based transfer learning (e.g., MISFIT pretraining).
    Built-in models implement forward_network(); forward() keeps MIST's XYZ
    tensor interface while optionally running the network in ZYX order.
    """

    def __init__(self) -> None:
        super().__init__()
        self.network_spatial_order = "xyz"

    @staticmethod
    def _reverse_spatial_axes(output: Any) -> Any:
        """Restore dense predictions, including auxiliary outputs, to XYZ."""
        if isinstance(output, Tensor) and output.ndim == 5:
            return output.permute(0, 1, 4, 3, 2).contiguous()
        if isinstance(output, dict):
            return {key: MISTModel._reverse_spatial_axes(value) for key, value in output.items()}
        if isinstance(output, list):
            return [MISTModel._reverse_spatial_axes(value) for value in output]
        if isinstance(output, tuple):
            return tuple(MISTModel._reverse_spatial_axes(value) for value in output)
        return output

    def forward(self, x: Tensor) -> Tensor | dict:
        """Accept B,C,X,Y,Z inputs and return predictions in the same order."""
        if self.network_spatial_order == "zyx":
            x = x.permute(0, 1, 4, 3, 2).contiguous()
            return self._reverse_spatial_axes(self.forward_network(x))
        return self.forward_network(x)

    def forward_network(self, x: Tensor) -> Tensor | dict:
        """Run the architecture in its configured internal spatial order.

        Implement this instead of forward() to support network_spatial_order.
        Legacy custom models that override forward() still work in XYZ order.
        """
        raise NotImplementedError

    @abstractmethod
    def get_encoder_state_dict(self) -> OrderedDict:
        """Return the encoder weights as a state dict.

        Keys must match those returned by self.state_dict() exactly. Only
        encoder weights are included — decoder, output heads, and deep
        supervision heads are excluded.

        Returns:
            OrderedDict of encoder parameter name → tensor.
        """

    def adapt_pretrained_state_dict(self, state_dict: dict) -> dict:
        """Adapt a pretrained state dict to this model before encoder loading.

        Override when pretrained tensors can be transformed to fit this model,
        for example resizing a learned position embedding pretrained at a
        different patch size. The default returns the state dict unchanged.

        Args:
            state_dict: Source state dict, already unwrapped and stripped of
                any DDP prefix.

        Returns:
            The (possibly modified) state dict.
        """
        return state_dict
