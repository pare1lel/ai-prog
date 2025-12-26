import nn, optim
import numpy as np
from ops import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, ToTensor, Normalize, RandomHorizontalFlip
from datasets import load_dataset, load_from_disk

class Model(nn.Module):
  """A simple model for Imagenet classification."""

  def __init__(self):
    super().__init__()
    self.c1 = nn.Conv2d(3, 4)
    self.c2 = nn.Conv2d(4, 6)
    self.c3 = nn.Conv2d(6, 8)
    self.c4 = nn.Conv2d(8, 10)
    self.fc1 = nn.Linear(10 * 6 * 6, 200)
    self.fc2 = nn.Linear(200, 200)

  def forward(self, x):
    x = self.c2(self.c1(x)).pool()  # 6x30x30
    x = self.c3(x).pool()           # 8x14x14
    x = self.c4(x).pool()           # 10x6x6
    x = x.flatten()
    x = self.fc1(x).relu()
    return self.fc2(x)

datasets = load_dataset('Maysee/tiny-imagenet')
# datasets = load_from_disk('~/tiny-imagenet')
_transforms = Compose([ToTensor(), Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]), RandomHorizontalFlip()])

def transforms(examples):
  examples['image'] = [_transforms(image.convert('RGB')) for image in examples['image']]
  return examples

if __name__ == '__main__':
  # Load the tiny-imagenet dataset
  train_dataset = datasets['train'].with_transform(transforms)
  test_dataset = datasets['valid'].with_transform(transforms)

  train_loader = DataLoader(train_dataset, batch_size=100, shuffle=True)
  test_loader = DataLoader(test_dataset, batch_size=100, shuffle=False)

  model = Model()
  optimizer = optim.Adam(model.parameters())

  # Train the model
  running_loss = 0.0
  for epoch in range(10):
    cnt = 0
    for batch in train_loader:
      x, y = batch['image'], batch['label']
      x = Tensor.make_const(x.numpy())
      y_onehot = np.zeros((y.shape[0], 200))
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
    for batch in test_loader:
      x, y = batch['image'], batch['label']
      x = Tensor.make_const(x.numpy())
      correct += np.sum(np.argmax(model(x).numpy(), axis = 1) == y.numpy())
      total += x.shape()[0]
    print(f'Accuracy {correct / total * 100:.2f}%')