import torch
import backend as bke
import numpy as np

class NDArray:
  """
  A multi-dimensional array class, use backend for computation.

  Attributes:
    data: bke.Blob
      The data stored in the NDArray.
    shape: list[int]
      The shape of the NDArray.
  """

  def __init__(self, other, val=0):
    """
    Initialize an NDArray object.

    Parameters:
      other: NDArray | np.ndarray | list | ...
        The data to be stored in the NDArray.
      val: float
        The value to fill the NDArray with if other is a list
    """
    if isinstance(other, NDArray):
      self.data = other.data
      self.shape = other.shape
    elif isinstance(other, np.ndarray):
      self.data = bke.Blob(other)
      self.shape = list(other.shape)
    elif isinstance(other, list):
      prod = 1
      for i in other:
        prod *= i
      self.data = bke.Blob(prod, val)
      self.shape = other
    else:
      other = np.array(other)
      self.data = bke.Blob(other)
      self.shape = list(other.shape)

  def numpy(self):
    """
    Return the data as a numpy array.

    Returns:
      np.ndarray
        The data stored in the NDArray.
    """
    return self.data.numpy(self.shape)

  def __len__(self):
    """Return the length of the NDArray."""
    return len(self.data)

  def __add__(self, other):
    """Add with NDArray or scalar."""
    out = NDArray(self.shape)
    if isinstance(other, NDArray):
      assert self.shape == other.shape
      bke.ewise_add(self.data, other.data, out.data)
    else:
      bke.scalar_add(self.data, other, out.data)
    return out
  
  __radd__ = __add__

  def __sub__(self, other):
    """Subtract with NDArray or scalar."""
    return self + (-other)
  
  def __rsub__(self, other):
    """Subtract from NDArray or scalar."""
    return other + (-self)

  def __mul__(self, other):
    """Multiply with NDArray or scalar."""
    out = NDArray(self.shape)
    if isinstance(other, NDArray):
      assert self.shape == other.shape
      bke.ewise_mul(self.data, other.data, out.data)
    else:
      bke.scalar_mul(self.data, other, out.data)
    return out

  __rmul__ = __mul__

  def __neg__(self):
    """Negate the NDArray."""
    return self * (-1)

  def maximum(self, other):
    """Maximum with NDArray or scalar."""
    out = NDArray(self.shape)
    if isinstance(other, NDArray):
      assert self.shape == other.shape
      bke.ewise_max(self.data, other.data, out.data)
    else:
      bke.scalar_max(self.data, other, out.data)
    return out

  def __eq__(self, other):
    """Equalization with NDArray or scalar."""
    out = NDArray(self.shape)
    if isinstance(other, NDArray):
      assert self.shape == other.shape
      bke.ewise_eq(self.data, other.data, out.data)
    else:
      bke.scalar_eq(self.data, other, out.data)
    return out

  def __ne__(self, other):
    """Not equal with NDArray or scalar."""
    return 1 - (self == other)

  def __ge__(self, other):
    """Greater or equal with NDArray or scalar."""
    out = NDArray(self.shape)
    if isinstance(other, NDArray):
      assert self.shape == other.shape
      bke.ewise_ge(self.data, other.data, out.data)
    else:
      bke.scalar_ge(self.data, other, out.data)
    return out

  def __gt__(self, other):
    """Greater with NDArray or scalar."""
    return (self >= other) * (self != other)

  def __lt__(self, other):
    """Less with NDArray or scalar."""
    return other > self

  def __le__(self, other):
    """Less or equal with NDArray or scalar."""
    return other >= self
  
  def __matmul__(self, other):
    """Matrix multiplication with NDArray."""
    assert len(self.shape) == 2 and len(other.shape) == 2
    assert self.shape[1] == other.shape[0]
    return matmul(self, other)

  def __truediv__(self, other):
    """Divide by NDArray or scalar."""
    out = NDArray(self.shape)
    if isinstance(other, NDArray):
      assert self.shape == other.shape
      bke.ewise_div(self.data, other.data, out.data)
    else:
      bke.scalar_div(self.data, other, out.data)
    return out

  def __pow__(self, other):
    """Power with scalar."""
    out = NDArray(self.shape)
    bke.scalar_pow(self.data, other, out.data)
    return out

  def sum(self, axis):
    """Sum over the given axes."""
    out = NDArray(self.shape[:axis])
    prod = 1
    for i in range(axis, len(self.shape)):
      prod *= self.shape[i]
    bke.sum(self.data, out.data)
    return out

  def broadcast_to(self, shape):
    """Broadcast the NDArray to the given shape."""
    out = NDArray(shape)
    bke.broadcast(self.data, out.data)
    return out

  def log(self):
    """Element-wise natural logarithm."""
    out = NDArray(self.shape)
    bke.ewise_log(self.data, out.data)
    return out

  def exp(self):
    """Element-wise exponential."""
    out = NDArray(self.shape)
    bke.ewise_exp(self.data, out.data)
    return out

  def pool(self):
    """Max pooling over 2x2 windows."""
    out = NDArray(self.shape[:-2] + [self.shape[-2] // 2, self.shape[-1] // 2])
    bke.pool2d_forward(self.data, out.data, self.shape[-2], self.shape[-1])
    return out

  def conv(self, kernel):
    """2D convolution with the given kernel."""
    assert len(self.shape) == 4 and len(kernel.shape) == 4
    out = NDArray([self.shape[0], kernel.shape[0], self.shape[2] - 2, self.shape[3] - 2])
    bke.conv2d_forward(self.data, kernel.data, out.data,
        self.shape[1], kernel.shape[0], self.shape[2], self.shape[3])
    return out

  def reshape(self, shape):
    """Reshape the NDArray to the given shape."""
    out = NDArray(self)
    out.shape = shape
    return out


def matmul(A, B, tA=False, tB=False):
  """
  Matrix multiplication of two NDArrays.

  Parameters:
    A: NDArray
      The left matrix.
    B: NDArray
      The right matrix.
    tA: bool
      Whether to transpose A.
    tB: bool
      Whether to transpose B.
  
  Returns:
    NDArray
      The result of the matrix multiplication.
  """
  m = A.shape[1] if tA else A.shape[0]
  n = B.shape[0] if tB else B.shape[1]
  k = A.shape[0] if tA else A.shape[1]
  out = NDArray([m, n])
  bke.gemm(tA, tB, m, n, k, 1, A.data, B.data, 0, out.data)
  return out

def pool_back(out_grad, in_data):
  """
  Backward pass of max pooling.

  Parameters:
    out_grad: NDArray
      The gradient of the output.
    in_data: NDArray
      The input data.
  
  Returns:
    NDArray
      The gradient of the input.
  """
  in_grad = NDArray(in_data.shape)
  bke.pool2d_backward(in_data.data, out_grad.data, in_grad.data, in_data.shape[-2], in_data.shape[-1])
  return in_grad

def conv_back(out_grad, in_data, kernel):
  """
  Backward pass of 2D convolution.

  Parameters:
    out_grad: NDArray
      The gradient of the output.
    in_data: NDArray
      The input data.
    kernel: NDArray
      The convolution kernel.
  
  Returns:
    Tuple[NDArray, NDArray]
      The gradient of the input and the kernel.
  """
  in_grad = NDArray(in_data.shape)
  kernel_grad = NDArray(kernel.shape)
  bke.conv2d_backward(in_data.data, kernel.data, out_grad.data, in_grad.data, kernel_grad.data,
      in_data.shape[1], kernel.shape[0], in_data.shape[2], in_data.shape[3])
  return in_grad, kernel_grad