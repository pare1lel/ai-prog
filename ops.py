import ndarray as nd
import numpy as np
from ndarray import NDArray

class Tensor:
  """
  A node in the computation graph.

  Attributes:
    op: Op | None
      The operation performed on the tensor (None for constant).
    args: List[Tensor]
      The arguments to the operation.
    cached: NDArray
      The cached result of the operation.
    grad: NDArray
      The gradient of the tensor.
  """

  def __init__(self, op, args):
    """
    Initialize a non-constant Tensor object.

    Parameters:
      op: Op
        The operation performed on the tensor.
      args: List[Tensor]
        The arguments to the operation.
    """
    self.op = op
    self.args = args
    self.cached = None
    self.grad = None

  @staticmethod
  def make_const(data):
    """
    Initialize a constant Tensor object.

    Parameters:
      data: NDArray | np.ndarray | ...
        The data stored in the tensor.
    """
    tensor = Tensor.__new__(Tensor)
    tensor.op = None
    tensor.args = []
    tensor.cached = NDArray(data)
    tensor.grad = None
    return tensor

  def cached_data(self):
    """
    Return the cached data.

    Returns:
      NDArray
        The cached data.
    """
    if self.cached is None:
      self.cached = self.op.compute(*[arg.cached_data() for arg in self.args])
    return self.cached

  def numpy(self):
    """
    Return the data as a numpy array.

    Returns:
      np.ndarray
        The data stored in the tensor.
    """
    return self.cached_data().numpy()

  def shape(self):
    return self.cached_data().shape

  def backward(self, out_grad=None):
    """
    Compute the gradients of the tensor.

    Parameters:
      out_grad: NDArray | None
        The gradient of the output node.
    """
    if out_grad is None:
      out_grad = NDArray(self.shape(), 1)
    compute_gradients(self, out_grad)

  def relu(self):
    """
    Apply the ReLU operator.

    Returns:
      Tensor
        The output node.
    """
    return Relu()(self)
  
  def __add__(self, other):
    if isinstance(other, Tensor):
      return EwiseAdd()(self, other)
    else:
      return ScalarAdd(other)(self)
  
  def __neg__(self):
    return self * (-1)

  def __sub__(self, other):
    if isinstance(other, Tensor):
      return EwiseAdd()(self, -other)
    else:
      return ScalarAdd(-other)(self)

  def __mul__(self, other):
    if isinstance(other, Tensor):
      return EwiseMul()(self, other)
    else:
      return ScalarMul(other)(self)

  def __truediv__(self, other):
    if isinstance(other, Tensor):
      return EwiseDiv()(self, other)
    else:
      return ScalarDiv(other)(self)

  def __pow__(self, other):
    return ScalarPow(other)(self)

  def __matmul__(self, other):
    return Matmul(False, False)(self, other)

  def sum(self, axis):
    return Summation(axis)(self)

  def exp(self):
    return Exp()(self)

  def log(self):
    return Log()(self)

  def pool(self):
    return Pool()(self)

  def conv(self, kernel):
    return Conv()(self, kernel)

  def flatten(self):
    return Flatten()(self)

  __radd__ = __add__
  __rmul__ = __mul__
  __rmatmul__ = __matmul__


class Op:
  """A base class for operators."""

  def __call__(self, *args):
    """
    Call the operator on the given arguments.

    Parameters:
      args: List[Tensor]
        The input nodes of the operator.

    Returns:
      Tensor
        The output node of the operator.
    """
    return Tensor(self, args)

  def compute(self, *args):
    """
    Compute the operator on the given arguments.

    Parameters:
      args: List[NDArray]
        The arguments to the operator.

    Returns:
      NDArray
        The result of the operator.
    """
    raise NotImplementedError

  def gradient(self, out_grad, node):
    """
    Compute partial adjoint of each input node.

    Parameters:
      out_grad: NDArray
        The gradient of the output node.
      node: Tensor
        The output node.
    
    Returns:
      NDArray | Tuple[NDArray] | List[NDArray]
        The gradients of the input nodes.
    """
    raise NotImplementedError

  def gradient_as_tuple(self, out_grad, node):
    """Convert the result gradient to a tuple."""
    res = self.gradient(out_grad, node)
    if isinstance(res, tuple):
      return res
    elif isinstance(res, list):
      return tuple(res)
    else:
      return (res,)


class EwiseAdd(Op):
  """Element-wise addition operator."""

  def compute(self, a, b):
    return a + b

  def gradient(self, out_grad, node):
    return out_grad, out_grad


class ScalarAdd(Op):
  """Scalar addition operator."""

  def __init__(self, scalar):
    """
    Initialize a ScalarAdd object.

    Parameters:
      scalar: float
        The scalar to add.
    """
    self.scalar = scalar

  def compute(self, a):
    return a + self.scalar

  def gradient(self, out_grad, node):
    return out_grad


class EwiseMul(Op):
  """Element-wise multiplication operator."""

  def compute(self, a, b):
    return a * b

  def gradient(self, out_grad, node):
    a = node.args[0].cached_data()
    b = node.args[1].cached_data()
    return out_grad * b, out_grad * a


class ScalarMul(Op):
  """Scalar multiplication operator."""

  def __init__(self, scalar):
    """
    Initialize a ScalarMul object.

    Parameters:
      scalar: float
        The scalar to multiply by.
    """
    self.scalar = scalar

  def compute(self, a):
    return a * self.scalar

  def gradient(self, out_grad, node):
    return out_grad * self.scalar


class EwiseDiv(Op):
  """Element-wise division operator."""

  def compute(self, a, b):
    return a / b

  def gradient(self, out_grad, node):
    a = node.args[0].cached_data()
    b = node.args[1].cached_data()
    return out_grad / b, -out_grad * a / b / b


class ScalarDiv(Op):
  """Scalar division operator."""

  def __init__(self, scalar):
    """
    Initialize a ScalarDiv object.

    Parameters:
      scalar: float
        The scalar to divide by.
    """
    self.scalar = scalar

  def compute(self, a):
    return a / self.scalar

  def gradient(self, out_grad, node):
    return out_grad / self.scalar


class ScalarPow(Op):
  """Scalar power operator."""

  def __init__(self, scalar):
    """
    Initialize a ScalarPow object.

    Parameters:
      scalar: float
        The scalar to raise to.
    """
    self.scalar = scalar

  def compute(self, a):
    return a ** self.scalar

  def gradient(self, out_grad, node):
    return node.args[0].cached_data() ** (self.scalar - 1) * out_grad * self.scalar


class Relu(Op):
  """Rectified linear unit operator."""

  def compute(self, a):
    return a.maximum(0)

  def gradient(self, out_grad, node):
    out = node.cached_data()
    return out_grad * (out > 0)


class Matmul(Op):
  """Matrix multiplication operator."""

  def __init__(self, ta, tb):
    """
    Initialize a Matmul object.

    Parameters:
      ta: bool
        Whether to transpose the first matrix.
      tb: bool
        Whether to transpose the second matrix.
    """
    self.ta = ta
    self.tb = tb
  
  def compute(self, a, b):
    return nd.matmul(a, b, self.ta, self.tb)
  
  def gradient(self, out_grad, node):
    lhs = node.args[0].cached_data()
    rhs = node.args[1].cached_data()
    lgrad = nd.matmul(rhs, out_grad, self.tb, True) if self.ta else nd.matmul(out_grad, rhs, False, not self.tb)
    rgrad = nd.matmul(out_grad, lhs, False, self.ta) if self.tb else nd.matmul(lhs, out_grad, not self.ta, False)
    return lgrad, rgrad

def matmul(a, b, ta=False, tb=False):
  return Matmul(ta, tb)(a, b)


class Summation(Op):
  """Summation operator."""

  def __init__(self, axis):
    """
    Initialize a Summation object.

    Parameters:
      axis: int
        The lowest axis to sum over.
    """
    self.axis = axis

  def compute(self, a):
    return a.sum(self.axis)

  def gradient(self, out_grad, node):
    return out_grad.broadcast_to(node.args[0].shape())


class Exp(Op):
  """Exponential operator."""

  def compute(self, a):
    return a.exp()

  def gradient(self, out_grad, node):
    return out_grad * node.cached_data()


class Log(Op):
  """Natural logarithm operator."""

  def compute(self, a):
    return a.log()

  def gradient(self, out_grad, node):
    return out_grad / node.args[0].cached_data()


class Pool(Op):
  """Max pooling operator."""

  def compute(self, a):
    return a.pool()

  def gradient(self, out_grad, node):
    return nd.pool_back(out_grad, node.args[0].cached_data())


class Conv(Op):
  """2D convolution operator."""

  def compute(self, a, kernel):
    return a.conv(kernel)

  def gradient(self, out_grad, node):
    return nd.conv_back(out_grad, node.args[0].cached_data(), node.args[1].cached_data())


class Flatten(Op):
  """Flatten operator."""

  def compute(self, a):
    shape = [a.shape[0], len(a) // a.shape[0]]
    return a.reshape(shape)

  def gradient(self, out_grad, node):
    return out_grad.reshape(node.args[0].shape())

###########################
# Autograd implementation #
###########################

def topo_sort_dfs(node, visited, topo_order):
  """
  Perform a depth-first search on the graph.

  Parameters:
    node: Tensor
      The current node.
    visited: Set[Tensor]
      The visited nodes.
    topo_order: List[Tensor]
      The topological order.
  """
  visited.add(node)
  for arg in node.args:
    if arg not in visited:
      topo_sort_dfs(arg, visited, topo_order)
  topo_order.append(node)

def find_topo_sort(node_list):
  """
  Find the topological order ending at the given nodes.

  Parameters:
    node_list: List[Tensor]
      The nodes to end at.
  
  Returns:
    List[Tensor]
      The topological order.
  """
  visited = set()
  topo_order = []
  for node in node_list:
    if node not in visited:
      topo_sort_dfs(node, visited, topo_order)
  return topo_order

def sum_node_list(node_list):
  """
  Custom sum function for node list.

  Parameters:
    node_list: List[Tensor]
      The nodes to sum.
  
  Returns:
    Tensor
      The sum of the nodes.
  """
  from operator import add
  from functools import reduce
  return reduce(add, node_list)

def compute_gradients(out_node, out_grad):
  """
  Compute the gradients of the nodes and store them in the grad attribute.

  Parameters:
    out_node: Tensor
      The output node.
    out_grad: NDArray
      The gradient of the output node.
  """
  adjoints = {}
  adjoints[out_node] = [out_grad]
  reverse_topo_order = reversed(find_topo_sort([out_node]))
  for node in reverse_topo_order:
    node.grad = sum_node_list(adjoints[node])
    if node.op is not None:
      in_grads = node.op.gradient_as_tuple(node.grad, node)
      for arg, in_grad in zip(node.args, in_grads):
        if arg not in adjoints:
          adjoints[arg] = []
        adjoints[arg].append(in_grad)