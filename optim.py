from ndarray import NDArray
from collections import defaultdict

class Optimizer:
  """Optimizes the parameters of a model."""  

  def __init__(self, params):
    """
    Initializes the optimizer with the parameters to optimize.

    Args:
      params: List[Tensor]
        The parameters to optimize.
    """
    self.params = params
  
  def step(self):
    """
    Updates the parameters based on the gradients.
    """
    raise NotImplementedError


class SGD(Optimizer):
  """Stochastic Gradient Descent optimizer."""

  def __init__(self, params, lr = 0.01, momentum = 0.0):
    """
    Initializes the optimizer with the parameters to optimize.

    Args:
      params: List[Tensor]
        The parameters to optimize.
      lr: float
        The learning rate.
      momentum: float
        The momentum factor.
    """
    super().__init__(params)
    self.lr = lr
    self.momentum = momentum
    self.u = defaultdict(float)

  def step(self):
    """
    Updates the parameters based on the gradients.
    """
    for param in self.params:
      self.u[param] = self.momentum * self.u[param] + (1 - self.momentum) * param.grad
      param.cached = param.cached - self.lr * self.u[param]


class Adam(Optimizer):
  """Adam optimizer."""

  def __init__(self, params, lr = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-8):
    """
    Initializes the optimizer with the parameters to optimize.

    Args:
      params: List[Tensor]
        The parameters to optimize.
      lr: float
        The learning rate.
      beta1: float
        The exponential decay rate for the first moment estimates.
      beta2: float
        The exponential decay rate for the second moment estimates.
      eps: float
        A small constant for numerical stability.
    """
    super().__init__(params)
    self.lr = lr
    self.beta1 = beta1
    self.beta2 = beta2
    self.eps = eps
    self.t = 0
    self.m = defaultdict(float)
    self.v = defaultdict(float)

  def step(self):
    """
    Updates the parameters based on the gradients.
    """
    self.t += 1
    for param in self.params:
      self.m[param] = self.beta1 * self.m[param] + (1 - self.beta1) * param.grad
      self.v[param] = self.beta2 * self.v[param] + (1 - self.beta2) * (param.grad ** 2)
      m_hat = self.m[param] / (1 - self.beta1 ** self.t)
      v_hat = self.v[param] / (1 - self.beta2 ** self.t)
      param.cached = param.cached - self.lr * m_hat / (v_hat ** 0.5 + self.eps)