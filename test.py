import unittest, torch, nn
import numpy as np
from ndarray import NDArray
from ops import Tensor

class TestNDArray(unittest.TestCase):
  def test_relu(self):
    """Test the ReLU module."""
    a = Tensor.make_const(np.random.randn(3, 4).astype(np.float32))
    out_grad = NDArray(np.random.randn(3, 4).astype(np.float32))

    b = a.relu()
    b.backward(out_grad)

    a_torch = torch.tensor(a.numpy(), requires_grad=True)
    b_torch = torch.relu(a_torch)
    b_torch.backward(torch.tensor(out_grad.numpy()))

    self.assertTrue(np.allclose(b.numpy(), b_torch.detach().numpy()))
    self.assertTrue(np.allclose(a_torch.grad.numpy(), a.grad.numpy()))

  def test_linear(self):
    """Test the Linear module."""
    a = Tensor.make_const(np.random.randn(3, 4).astype(np.float32))
    out_grad = NDArray(np.random.randn(3, 5).astype(np.float32))
    fc = nn.Linear(4, 5)

    b = fc(a)
    b.backward(out_grad)

    a_torch = torch.tensor(a.numpy(), requires_grad=True)
    fc_torch = torch.nn.Linear(4, 5)
    fc_torch.weight.data = torch.tensor(fc.weight.numpy().T)
    fc_torch.bias.data = torch.tensor(fc.bias.numpy().reshape(-1))
    b_torch = fc_torch(a_torch)
    b_torch.backward(torch.tensor(out_grad.numpy()))

    self.assertTrue(np.allclose(b.numpy(), b_torch.detach().numpy()))
    self.assertTrue(np.allclose(fc_torch.weight.grad.T.numpy(), fc.weight.grad.numpy()))
    self.assertTrue(np.allclose(fc_torch.bias.grad.numpy(), fc.bias.grad.numpy()))
    self.assertTrue(np.allclose(a_torch.grad.numpy(), a.grad.numpy()))

  def test_conv2d(self):
    """Test the Conv2d module."""
    a = Tensor.make_const(np.random.randn(3, 3, 5, 5).astype(np.float32))
    out_grad = NDArray(np.random.randn(3, 4, 3, 3).astype(np.float32))
    conv = nn.Conv2d(3, 4)

    b = conv(a)
    b.backward(out_grad)

    a_torch = torch.tensor(a.numpy(), requires_grad=True)
    conv_torch = torch.nn.Conv2d(3, 4, 3, bias=False)
    conv_torch.weight.data = torch.tensor(conv.weight.numpy())
    b_torch = conv_torch(a_torch)
    b_torch.backward(torch.tensor(out_grad.numpy()))

    self.assertTrue(np.allclose(b.numpy(), b_torch.detach().numpy(), atol=1e-6))
    self.assertTrue(np.allclose(a_torch.grad.numpy(), a.grad.numpy(), atol=1e-6))
    self.assertTrue(np.allclose(conv_torch.weight.grad.numpy(), conv.weight.grad.numpy(), atol=1e-6))
  
  def test_pool2d(self):
    """Test the Pool2d module."""
    a = Tensor.make_const(np.random.randn(3, 3, 4, 4).astype(np.float32))
    out_grad = NDArray(np.random.randn(3, 3, 2, 2).astype(np.float32))

    b = a.pool()
    b.backward(out_grad)

    a_torch = torch.tensor(a.numpy(), requires_grad=True)
    b_torch = torch.nn.functional.max_pool2d(a_torch, 2)
    b_torch.backward(torch.tensor(out_grad.numpy()))

    self.assertTrue(np.allclose(b.numpy(), b_torch.detach().numpy()))
    self.assertTrue(np.allclose(a_torch.grad.numpy(), a.grad.numpy()))

if __name__ == '__main__':
  unittest.main()