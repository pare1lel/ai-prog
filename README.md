# Task 3: Custom Implementation

这部分的任务是使用 Cuda 和 Python 实现一个卷积神经网络的框架, 并用于 MNIST 的图像分类任务.

我将这个框架划分为四层抽象, 从而简化实现, 该方法参考了 HW4 和 HW5 的 code base.  
运行 `python3 setup.py develop` 编译 Cuda 后端, 之后即可运行 `test.py` 测试一部分模块,  
或者运行 `train_mnist.py` 训练对 MNIST 数据集进行分类的神经网络.

我在 `backend.cu` 中定义结构体 `Blob`, 它是 `thrust::device_vector` 的简单封装, 只记录 Tensor 的长度.  
我使用 Cuda 的 Thrust 和 CuBLAS 等库实现相关功能, 包括卷积层和池化层的前向和后向传播.

我在 `ndarray.py` 中定义 Python 类 `NDArray`, 它记录 Tensor 的形状和底层的 `Blob`.  
它借助 Python 的内存管理机制来实现 Tensor 的内存管理.  
通过 `setup.py` 完成的绑定与底层 Cuda 代码交互, 实现相关功能, 例如 Tensor 的各种基本运算.

我在 `ops.py` 中定义 Python 类 `Tensor`, 实现各种可以进行反向传播 (求导) 的算子 `Op`, 进而实现自动微分.  
每个 `Tensor` 都是计算图上的一个节点, 记录对应的运算和输入的 `Tensor`.  
使用 HW4 中实现的拓扑排序和递推过程即可求出所有 `Tensor` 的梯度.

我在 `nn.py` 和 `optim.py` 中定义神经网络的模块 `Module` 并实现 SGD 和 Adam 优化器.  
每个 `Module` 都包含一系列由优化器更新的参数 `Parameter`, 并对前向传播过程进行封装.

此时 `train_mnist.py` 的实现与使用 Pytorch 几乎一致.  
定义模块, 实现前向和后向传播, 调用优化器就完成了一轮更新.

使用与 Task 1 相同的网络结构, 在 [MistGPU](https://mistgpu.com/) 的 RTX4070Ti 机器上,  
使用 Adam 优化器, 训练 5 个 Epoch, 运行时间和准确率如下:

| Batch Size | 运行时间 | 准确率 |
| :-: | :-: | :-: |
| 32 | 274s | 98.4% |
| 50 | 216s | 98.28% |
| 64 | 190s | 98.27% |
| 100 | 158s | 98.24% |

准确率与 PyTorch 的实现没有显著区别, 而运行时间大约是 PyTorch 的 3 到 4 倍.

我的实现通过了 `test.py` 的测试, 达到了较高的准确率, 说明实现的正确性应该是没有问题的.

而运行时的低效率可能是没有实现更好的内存管理 (如内存池),  
频繁在 GPU 上分配和释放内存, 以及计算过程中频繁的同步操作导致的.

运行时间随 Batch Size 增加而显著降低, 这也佐证了效率瓶颈在于内存分配和同步操作.  
可能的改进方案包括使用内存池复用各个 Tensor 的空间, 或使用更高效的方式完成计算等, 但我不会 :(

## Bonus: Tiny-ImageNet 图像分类

个人认为老师出 Bonus 的目的是要求使用更高明的方式实现这个框架, 从而完成更大规模的训练.  
但助教都说可以用这个小数据集了, 那就直接试试吧(

我的实现与 MNIST 上的训练没有什么区别, 处理一下数据集即可.

在 `train_imagenet.py` 中使用类似的网络结构和 Adam 优化器, 设置 Batch Size 为 100, 训练 10 个 Epoch.  
花费 17 分钟 40 秒, 在验证集上达到 22.25% 的准确率.

改进网络结构可能达到更高的准确率, 但是我不会, ~~所以改进网络结构不太可能~~.
