from ops import Tensor
from ndarray import NDArray
import numpy as np

class Parameter(Tensor):
  """A kind of Tensor to be used for optimizer."""

  @staticmethod
  def make_const(data):
    """
    Initialize a constant Parameter object.

    Parameters:
      data: NDArray | np.ndarray | ...
        The data stored in the tensor.
    """
    tensor = Parameter.__new__(Parameter)
    tensor.op = None
    tensor.args = []
    tensor.cached = NDArray(data)
    tensor.grad = None
    return tensor

def get_params(value):
  """
  Get parameters from value.

  Parameters:
    value: Parameter | Module | Dict | List | Tuple | ...
      The value to get parameters from.
  """
  if isinstance(value, Parameter):
    return [value]
  elif isinstance(value, Module):
    return value.parameters()
  elif isinstance(value, dict):
    return sum([get_params(v) for v in value.values()], [])
  elif isinstance(value, (list, tuple)):
    return sum([get_params(v) for v in value], [])
  else:
    return []


class Module:
  """A base class for Network modules."""

  def forward(self, *args):
    """
    Compute the forward pass.

    Parameters:
      args: List[Tensor]
        The input nodes.

    Returns:
      Tensor
        The output node.
    """
    raise NotImplementedError

  def parameters(self):
    return get_params(self.__dict__)

  def __call__(self, *args):
    return self.forward(*args)


class Linear(Module):
  """The Linear module."""

  def __init__(self, in_features, out_features):
    bound = 1 / (in_features ** 0.5)
    self.weight = Parameter.make_const(np.random.uniform(-bound, bound, (in_features, out_features)).astype(np.float32))
    self.bias = Parameter.make_const(np.random.uniform(-bound, bound, (1, out_features)).astype(np.float32))

  def forward(self, x):
    ones = Tensor.make_const(np.ones((x.shape()[0], 1)))
    return x @ self.weight + ones @ self.bias


class Conv2d(Module):
  """The Conv2d module."""

  def __init__(self, in_channels, out_channels):
    bound = 1 / ((in_channels ** 0.5) * 3)
    self.weight = Parameter.make_const(np.random.uniform(-bound, bound, (out_channels, in_channels, 3, 3)).astype(np.float32))

  def forward(self, x):
    return x.conv(self.weight)