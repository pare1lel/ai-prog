#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <numeric>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>
#include <thrust/device_vector.h>
#include "cublas_v2.h"
namespace py = pybind11;

// A bunch of float numbers
struct Blob {
  // The vector of float numbers
  thrust::device_vector<float> dt;

  /**
   * @brief Construct a new Blob object
   *
   * @param n The number of float numbers
   * @param val The initial value
   */
  Blob(size_t n, float val = 0) : dt(n, val) {}

  /**
   * @brief Construct a new Blob object
   *
   * @param arr A numpy array of float numbers
   */
  Blob(py::array_t<float> arr) {
    auto buf = arr.request();
    dt = thrust::device_vector<float>((float *)buf.ptr, (float *)buf.ptr + buf.size);
  }

  /**
   * @brief Copy constructor
   *
   * @param b The Blob object to be copied
   */
  Blob(const Blob &b) : dt(b.dt) {}
};

/**
 * @brief Element-wise addition of two Blobs
 *
 * @param a The first Blob
 * @param b The second Blob
 * @param c The result Blob
 */
void ewise_add(const Blob &a, const Blob &b, Blob &c) {
  thrust::transform(a.dt.begin(), a.dt.end(), b.dt.begin(), c.dt.begin(), thrust::plus<float>());
}

/**
 * @brief Scalar addition to a Blob
 *
 * @param a The Blob
 * @param b The scalar
 * @param c The result Blob
 */
void scalar_add(const Blob &a, float b, Blob &c) {
  thrust::transform(a.dt.begin(), a.dt.end(), c.dt.begin(), [=] __device__ (float x) { return x + b; });
}

/**
 * @brief Element-wise multiplication of two Blobs
 *
 * @param a The first Blob
 * @param b The second Blob
 * @param c The result Blob
 */
void ewise_mul(const Blob &a, const Blob &b, Blob &c) {
  thrust::transform(a.dt.begin(), a.dt.end(), b.dt.begin(), c.dt.begin(), thrust::multiplies<float>());
}

/**
 * @brief Scalar multiplication to a Blob
 *
 * @param a The Blob
 * @param b The scalar
 * @param c The result Blob
 */
void scalar_mul(const Blob &a, float b, Blob &c) {
  thrust::transform(a.dt.begin(), a.dt.end(), c.dt.begin(), [=] __device__ (float x) { return x * b; });
}

/**
 * @brief Element-wise maximum of two Blobs
 *
 * @param a The first Blob
 * @param b The second Blob
 * @param c The result Blob
 */
void ewise_max(const Blob &a, const Blob &b, Blob &c) {
  thrust::transform(a.dt.begin(), a.dt.end(), b.dt.begin(), c.dt.begin(), thrust::maximum<float>());
}

/**
 * @brief Scalar maximum to a Blob
 *
 * @param a The Blob
 * @param b The scalar
 * @param c The result Blob
 */
void scalar_max(const Blob &a, float b, Blob &c) {
  thrust::transform(a.dt.begin(), a.dt.end(), c.dt.begin(), [=] __device__ (float x) { return max(x, b); });
}

/**
 * @brief Element-wise equality of two Blobs
 *
 * @param a The first Blob
 * @param b The second Blob
 * @param c The result Blob
 */
void ewise_eq(const Blob &a, const Blob &b, Blob &c) {
  thrust::transform(a.dt.begin(), a.dt.end(), b.dt.begin(), c.dt.begin(), thrust::equal_to<float>());
}

/**
 * @brief Scalar equality to a Blob
 *
 * @param a The Blob
 * @param b The scalar
 * @param c The result Blob
 */
void scalar_eq(const Blob &a, float b, Blob &c) {
  thrust::transform(a.dt.begin(), a.dt.end(), c.dt.begin(), [=] __device__ (float x) { return x == b; });
}

/**
 * @brief Element-wise greater or equal of two Blobs
 *
 * @param a The first Blob
 * @param b The second Blob
 * @param c The result Blob
 */
void ewise_ge(const Blob &a, const Blob &b, Blob &c) {
  thrust::transform(a.dt.begin(), a.dt.end(), b.dt.begin(), c.dt.begin(), thrust::greater_equal<float>());
}

/**
 * @brief Scalar greater or equal to a Blob
 *
 * @param a The Blob
 * @param b The scalar
 * @param c The result Blob
 */
void scalar_ge(const Blob &a, float b, Blob &c) {
  thrust::transform(a.dt.begin(), a.dt.end(), c.dt.begin(), [=] __device__ (float x) { return x >= b; });
}

/**
 * @brief Element-wise logarithm of a Blob
 *
 * @param a The Blob
 * @param b The result Blob
 */
void ewise_log(const Blob &a, Blob &b) {
  thrust::transform(a.dt.begin(), a.dt.end(), b.dt.begin(), [=] __device__ (float x) { return log(x); });
}

/**
 * @brief Element-wise exponential of a Blob
 *
 * @param a The Blob
 * @param b The result Blob
 */
void ewise_exp(const Blob &a, Blob &b) {
  thrust::transform(a.dt.begin(), a.dt.end(), b.dt.begin(), [=] __device__ (float x) { return exp(x); });
}

/**
 * @brief Element-wise division of two Blobs
 *
 * @param a The first Blob
 * @param b The second Blob
 * @param c The result Blob
 */
void ewise_div(const Blob &a, const Blob &b, Blob &c) {
  thrust::transform(a.dt.begin(), a.dt.end(), b.dt.begin(), c.dt.begin(), thrust::divides<float>());
}

/**
 * @brief Scalar division to a Blob
 *
 * @param a The Blob
 * @param b The scalar
 * @param c The result Blob
 */
void scalar_div(const Blob &a, float b, Blob &c) {
  thrust::transform(a.dt.begin(), a.dt.end(), c.dt.begin(), [=] __device__ (float x) { return x / b; });
}

/**
 * @brief Scalar power to a Blob
 *
 * @param a The Blob
 * @param b The scalar
 * @param c The result Blob
 */
void scalar_pow(const Blob &a, float b, Blob &c) {
  thrust::transform(a.dt.begin(), a.dt.end(), c.dt.begin(), [=] __device__ (float x) { return pow(x, b); });
}

/**
 * @brief General matrix multiplication
 *
 * This function computes the matrix product of two matrices:
 * C = alpha * A * B + beta * C.
 *
 * @param transA Whether to transpose A
 * @param transB Whether to transpose B
 * @param m The number of rows of matrix op(A) and C
 * @param n The number of columns of matrix op(B) and C
 * @param k The number of columns of matrix op(A) and rows of matrix op(B)
 * @param alpha The scalar alpha
 * @param A The matrix A
 * @param B The matrix B
 * @param beta The scalar beta
 * @param C The matrix C
 */
void gemm(bool transA, bool transB, int m, int n, int k,
    float alpha, const Blob &A, const Blob &B, float beta, Blob &C) {
  assert(A.dt.size() == m * k && B.dt.size() == k * n && C.dt.size() == m * n);
  cublasHandle_t handle; cublasCreate(&handle);
  cublasOperation_t transa = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t transb = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  int lda = transA ? m : k, ldb = transB ? k : n;
  cublasSgemm(handle, transb, transa, n, m, k, &alpha, B.dt.data().get(), ldb, A.dt.data().get(), lda, &beta, C.dt.data().get(), n);
  cublasDestroy(handle);
}

// General matrix multiplication (for float pointer)
void gemm_gpu(bool transA, bool transB, int m, int n, int k,
    float alpha, const float *A, const float *B, float beta, float *C) {
  cublasHandle_t handle; cublasCreate(&handle);
  cublasOperation_t transa = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t transb = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  int lda = transA ? m : k, ldb = transB ? k : n;
  cublasSgemm(handle, transb, transa, n, m, k, &alpha, B, ldb, A, lda, &beta, C, n);
  cublasDestroy(handle);
}

/**
 * @brief Sum of a Blob over a dimension
 *
 * @param a The Blob
 * @param m The dimension to sum over
 * @param b The result Blob
 */
void sum(const Blob &a, Blob &b) {
  size_t n = b.dt.size(), m = a.dt.size() / n;
  assert(n * m == a.dt.size());
  if (n < m) {
    for (size_t i = 0; i < n; ++i)
      b.dt[i] = thrust::reduce(a.dt.begin() + i * m, a.dt.begin() + (i + 1) * m);
  } else {
    const float *ptr = a.dt.data().get();
    thrust::counting_iterator<int> idx = thrust::make_counting_iterator(0);
    thrust::transform(idx, idx + n, b.dt.begin(), [=] __device__ (int i) {
      float sum = 0;
      for (int j = 0; j < m; ++j)
        sum += ptr[i * m + j];
      return sum;
    });
  }
}

/**
 * @brief Broadcast a Blob to a dimension
 *
 * @param a The Blob
 * @param m The dimension to broadcast
 * @param b The result Blob
 */
void broadcast(const Blob &a, Blob &b) {
  size_t n = a.dt.size(), m = b.dt.size() / n;
  assert(b.dt.size() == n * m);
  const float *ptr = a.dt.data().get();
  thrust::counting_iterator<int> idx = thrust::make_counting_iterator(0);
  thrust::transform(idx, idx + b.dt.size(), b.dt.begin(), [=] __device__ (int i) { return ptr[i / m]; });
}

/**
 * @brief 3x3 Convolution forward operator
 *
 * @param input The input Blob
 * @param kernel The kernel Blob
 * @param output The output Blob
 * @param Ci The number of input channels
 * @param Co The number of output channels
 * @param H The height of the input
 * @param W The width of the input
 */
void conv2d_forward(const Blob &input, const Blob &kernel, Blob &output,
    int Ci, int Co, int H, int W) {
  int N = input.dt.size() / (Ci * H * W);
  assert(input.dt.size() == N * Ci * H * W);
  assert(kernel.dt.size() == Co * Ci * 3 * 3);
  assert(output.dt.size() == N * Co * (H - 2) * (W - 2));
  thrust::device_vector<float> im2col(N * (H - 2) * (W - 2) * Ci * 3 * 3);
  thrust::counting_iterator<int> idx = thrust::make_counting_iterator(0);
  const float *input_ptr = input.dt.data().get();
  thrust::transform(idx, idx + im2col.size(), im2col.begin(), [=] __device__ (int index) {
    int j = index % 3; index /= 3;
    int i = index % 3; index /= 3;
    int c = index % Ci; index /= Ci;
    int w = index % (W - 2); index /= (W - 2);
    int h = index % (H - 2), n = index / (H - 2);
    return input_ptr[((n * Ci + c) * H + h + i) * W + w + j];
  });
  // im2col * weight^T -> (N * (H - 2) * (W - 2), Co)
  thrust::device_vector<float> tmp(N * (H - 2) * (W - 2) * Co);
  gemm_gpu(false, true, N * (H - 2) * (W - 2), Co, Ci * 3 * 3, 1,
      im2col.data().get(), kernel.dt.data().get(), 0, tmp.data().get());
  // transpose to (N, Co, H - 2, W - 2)
  const float *tmp_ptr = tmp.data().get();
  thrust::transform(idx, idx + output.dt.size(), output.dt.begin(), [=] __device__ (int index) {
    int w = index % (W - 2); index /= (W - 2);
    int h = index % (H - 2); index /= (H - 2);
    int co = index % Co, n = index / Co;
    return tmp_ptr[((n * (H - 2) + h) * (W - 2) + w) * Co + co];
  });
}

/**
 * @brief 3x3 Convolution backward operator
 *
 * @param input The input Blob
 * @param kernel The kernel Blob
 * @param output_grad The output gradient Blob
 * @param input_grad The input gradient Blob
 * @param kernel_grad The kernel gradient Blob
 * @param Ci The number of input channels
 * @param Co The number of output channels
 * @param H The height of the input
 * @param W The width of the input
 */
void conv2d_backward(const Blob &input, const Blob &kernel, const Blob &output_grad,
    Blob &input_grad, Blob &kernel_grad, int Ci, int Co, int H, int W) {
  int N = input.dt.size() / (Ci * H * W);
  assert(input.dt.size() == N * Ci * H * W);
  assert(kernel.dt.size() == Co * Ci * 3 * 3);
  assert(output_grad.dt.size() == N * Co * (H - 2) * (W - 2));
  assert(input_grad.dt.size() == N * Ci * H * W);
  assert(kernel_grad.dt.size() == Co * Ci * 3 * 3);
  thrust::device_vector<float> im2col(N * (H - 2) * (W - 2) * Ci * 3 * 3);
  thrust::counting_iterator<int> idx = thrust::make_counting_iterator(0);
  const float *input_ptr = input.dt.data().get();
  thrust::transform(idx, idx + im2col.size(), im2col.begin(), [=] __device__ (int index) {
    int j = index % 3; index /= 3;
    int i = index % 3; index /= 3;
    int c = index % Ci; index /= Ci;
    int w = index % (W - 2); index /= (W - 2);
    int h = index % (H - 2), n = index / (H - 2);
    return input_ptr[((n * Ci + c) * H + h + i) * W + w + j];
  });
  // Transform output_grad to (N * (H - 2) * (W - 2), Co)
  thrust::device_vector<float> tmp(N * (H - 2) * (W - 2) * Co);
  const float *output_grad_ptr = output_grad.dt.data().get();
  thrust::transform(idx, idx + output_grad.dt.size(), tmp.begin(), [=] __device__ (int index) {
    int co = index % Co; index /= Co;
    int w = index % (W - 2); index /= (W - 2);
    int h = index % (H - 2), n = index / (H - 2);
    return output_grad_ptr[((n * Co + co) * (H - 2) + h) * (W - 2) + w];
  });
  // tmp * weight -> (N * (H - 2) * (W - 2), Ci * 3 * 3)
  thrust::device_vector<float> im2col_grad(N * (H - 2) * (W - 2) * Ci * 3 * 3);
  gemm_gpu(false, false, N * (H - 2) * (W - 2), Ci * 3 * 3, Co, 1,
      tmp.data().get(), kernel.dt.data().get(), 0, im2col_grad.data().get());
  // col2im transform: (N * (H - 2) * (W - 2), Ci * 3 * 3) -> N * Ci * H * W
  const float *im2col_grad_ptr = im2col_grad.data().get();
  thrust::transform(idx, idx + input_grad.dt.size(), input_grad.dt.begin(), [=] __device__ (int index) {
    int j = index % W; index /= W;
    int i = index % H; index /= H;
    int c = index % Ci, n = index / Ci;
    float sum = 0;
    for (int k = 0; k < 3 && k <= i; ++k)
      for (int l = 0; l < 3 && l <= j; ++l) {
        int h = i - k, w = j - l;
        if (h < H - 2 && w < W - 2)
          sum += im2col_grad_ptr[((((n * (H - 2) + h) * (W - 2) + w) * Ci + c) * 3 + k) * 3 + l];
      }
    return sum;
  });
  // weight.grad = tmp^T * im2col
  gemm_gpu(true, false, Co, Ci * 3 * 3, N * (H - 2) * (W - 2), 1,
      tmp.data().get(), im2col.data().get(), 0, kernel_grad.dt.data().get());
}

/**
 * @brief 2x2 Max Pooling forward operator
 *
 * @param input The input Blob
 * @param output The output Blob
 * @param H The height of the input
 * @param W The width of the input
 */
void pool2d_forward(const Blob &input, Blob &output, int H, int W) {
  int N = input.dt.size() / (H * W), H2 = H / 2, W2 = W / 2;
  assert(input.dt.size() == N * H * W);
  assert(output.dt.size() == N * H2 * W2);
  const float *ptr = input.dt.data().get();
  thrust::counting_iterator<int> idx = thrust::make_counting_iterator(0);
  thrust::transform(idx, idx + output.dt.size(), output.dt.begin(), [=] __device__ (int i) {
    int w = i % W2; i /= W2;
    int h = i % H2, n = i / H2;
    int idx = (n * H + h * 2) * W + w * 2;
    float max_val = ptr[idx];
    max_val = max(max_val, ptr[idx + 1]);
    max_val = max(max_val, ptr[idx + W]);
    max_val = max(max_val, ptr[idx + W + 1]);
    return max_val;
  });
}

/**
 * @brief 2x2 Max Pooling backward operator
 *
 * @param input The input Blob
 * @param output_grad The output gradient Blob
 * @param input_grad The input gradient Blob
 * @param H The height of the input
 * @param W The width of the input
 */
void pool2d_backward(const Blob &input, const Blob &output_grad, Blob &input_grad, int H, int W) {
  int N = input.dt.size() / (H * W), H2 = H / 2, W2 = W / 2;
  assert(input.dt.size() == N * H * W);
  assert(output_grad.dt.size() == N * (H / 2) * (W / 2));
  assert(input_grad.dt.size() == N * H * W);;
  thrust::fill(input_grad.dt.begin(), input_grad.dt.end(), 0);
  const float *ptr = input.dt.data().get();
  const float *grad = output_grad.dt.data().get();
  float *grad_in = input_grad.dt.data().get();
  thrust::counting_iterator<int> idx = thrust::make_counting_iterator(0);
  thrust::for_each(idx, idx + output_grad.dt.size(), [=] __device__ (int i) {
    int w = i % W2; i /= W2;
    int h = i % H2, n = i / H2;
    int idx = (n * H + h * 2) * W + w * 2;
    float max_val = ptr[idx]; int max_idx = idx;
    if (ptr[idx + 1] > max_val) { max_val = ptr[idx + 1]; max_idx = idx + 1; }
    if (ptr[idx + W] > max_val) { max_val = ptr[idx + W]; max_idx = idx + W; }
    if (ptr[idx + W + 1] > max_val) { max_val = ptr[idx + W + 1]; max_idx = idx + W + 1; }
    grad_in[max_idx] = grad[(n * H / 2 + h) * W / 2 + w];
  });
}

PYBIND11_MODULE(backend, m) {
  m.doc() = "Backend of the AI framework"; // optional module docstring
  py::class_<Blob>(m, "Blob")
    .def(py::init([](size_t n, float val) { return Blob(n, val); }))
    .def(py::init([](py::array_t<float> arr) { return Blob(arr); }))
    .def("__len__", [](const Blob &b) { return b.dt.size(); })
    .def("numpy", [](const Blob &b, std::vector<size_t> shape) {
      py::array_t<float> arr(shape);
      auto buf = arr.request(); assert(b.dt.size() == buf.size);
      std::copy(b.dt.begin(), b.dt.end(), (float *)buf.ptr);
      return arr;
    });
  m.def("ewise_add", &ewise_add);
  m.def("scalar_add", &scalar_add);
  m.def("ewise_mul", &ewise_mul);
  m.def("scalar_mul", &scalar_mul);
  m.def("ewise_max", &ewise_max);
  m.def("scalar_max", &scalar_max);
  m.def("ewise_eq", &ewise_eq);
  m.def("scalar_eq", &scalar_eq);
  m.def("ewise_ge", &ewise_ge);
  m.def("scalar_ge", &scalar_ge);
  m.def("ewise_log", &ewise_log);
  m.def("ewise_exp", &ewise_exp);
  m.def("ewise_div", &ewise_div);
  m.def("scalar_div", &scalar_div);
  m.def("scalar_pow", &scalar_pow);
  m.def("gemm", &gemm);
  m.def("sum", &sum);
  m.def("broadcast", &broadcast);
  m.def("conv2d_forward", &conv2d_forward);
  m.def("conv2d_backward", &conv2d_backward);
  m.def("pool2d_forward", &pool2d_forward);
  m.def("pool2d_backward", &pool2d_backward);
}