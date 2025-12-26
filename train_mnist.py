import nn, optim
import numpy as np
from ops import Tensor
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

class Model(nn.Module):
  """A simple model for MNIST classification."""

  def __init__(self):
    super().__init__()
    self.c1 = nn.Conv2d(1, 3)
    self.c2 = nn.Conv2d(3, 6)
    self.c3 = nn.Conv2d(6, 12)
    self.c4 = nn.Conv2d(12, 10)
    self.fc1 = nn.Linear(160, 50)
    self.fc2 = nn.Linear(50, 10)

  def forward(self, x):
    x = self.c2(self.c1(x)).pool()
    x = self.c4(self.c3(x)).pool()
    x = x.flatten()
    x = self.fc1(x).relu()
    return self.fc2(x)

if __name__ == '__main__':
  # Load the MNIST dataset
  transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(0.5, 0.5)])
  train_dataset = datasets.MNIST('./data', train = True, download = True, transform = transform)
  test_dataset = datasets.MNIST('./data', train = False, download = True, transform = transform)
  train_loader = DataLoader(train_dataset, batch_size = 100, shuffle = True)
  test_loader = DataLoader(test_dataset, batch_size = 100, shuffle = False)

  # Initialize the model and optimizer
  model = Model()
  optimizer = optim.Adam(model.parameters())

  # Train the model
  running_loss = 0.0
  for epoch in range(5):
    cnt = 0
    for x, y in train_loader:
      x = Tensor.make_const(x.numpy())
      y_onehot = np.zeros((y.shape[0], 10))
      y_onehot[np.arange(y.shape[0]), y.numpy()] = 1
      y = Tensor.make_const(y_onehot)
      y_pred = model(x)
      loss = (y_pred.exp().sum(1).log().sum(0) - (y * y_pred).sum(0)) / x.shape()[0]
      loss.backward()
      optimizer.step()

      cnt += 1
      running_loss += loss.numpy()
      if cnt % 100 == 0:
        running_loss /= 100
        print(f'Epoch {epoch + 1}, Iteration {cnt}, Loss {running_loss}')
        running_loss = 0.0

    # Evaluate the model
    total = 0
    correct = 0
    for x, y in test_loader:
      x = Tensor.make_const(x.numpy())
      correct += np.sum(np.argmax(model(x).numpy(), axis = 1) == y.numpy())
      total += x.shape()[0]
    print(f'Accuracy {correct / total * 100:.2f}%')