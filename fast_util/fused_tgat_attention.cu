#include <climits>
#include <math_constants.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {

constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = 4;
constexpr float kSlope = 0.2f;

__device__ float warp_sum(float value) {
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffff, value, offset);
    }
    return __shfl_sync(0xffffffff, value, 0);
}

template <bool Backward>
__global__ void attention_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const int* __restrict__ ptr,
    const float* __restrict__ dropout, const float* __restrict__ dy,
    const float* __restrict__ output, float* __restrict__ result,
    float* __restrict__ stats_out, const float* __restrict__ stats_in,
    float* __restrict__ dk, float* __restrict__ dv,
    int rows, int heads, int dim, int k_stride, int v_stride) {
    const int row = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarp;
    if (row >= rows) return;
    const int lane = threadIdx.x % kWarp;
    const int second = lane + kWarp;
    const int node = row / heads;
    const int head = row % heads;
    const int begin = ptr[node];
    const int end = ptr[node + 1];
    const int base = row * dim;
    const float q0 = lane < dim ? q[base + lane] : 0.0f;
    const float q1 = second < dim ? q[base + second] : 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    float maximum = -CUDART_INF_F;
    float normalizer = 0.0f;
    float dy0 = 0.0f;
    float dy1 = 0.0f;
    float delta = 0.0f;
    if constexpr (Backward) {
        maximum = stats_in[2 * row];
        normalizer = stats_in[2 * row + 1];
        dy0 = lane < dim ? dy[base + lane] : 0.0f;
        dy1 = second < dim ? dy[base + second] : 0.0f;
        const float o0 = lane < dim ? output[base + lane] : 0.0f;
        const float o1 = second < dim ? output[base + second] : 0.0f;
        delta = warp_sum(fmaf(dy0, o0, dy1 * o1));
    }

    for (int edge = begin; edge < end; ++edge) {
        const int weight_index = edge * heads + head;
        const int offset = weight_index * dim;
        const int k_offset = edge * k_stride + head * dim;
        const int v_offset = edge * v_stride + head * dim;
        const float k0 = lane < dim ? k[k_offset + lane] : 0.0f;
        const float k1 = second < dim ? k[k_offset + second] : 0.0f;
        const float v0 = lane < dim ? v[v_offset + lane] : 0.0f;
        const float v1 = second < dim ? v[v_offset + second] : 0.0f;
        const float dot = warp_sum(fmaf(q0, k0, q1 * k1));
        const float score = dot > 0.0f ? dot : kSlope * dot;
        const float mask = dropout ? dropout[weight_index] : 1.0f;
        if constexpr (Backward) {
            const float probability = __expf(score - maximum) * normalizer;
            const float dp = warp_sum(fmaf(dy0, v0, dy1 * v1)) * mask;
            const float ds = probability * (dp - delta) * (dot > 0.0f ? 1.0f : kSlope);
            const float weight = probability * mask;
            acc0 = fmaf(ds, k0, acc0);
            acc1 = fmaf(ds, k1, acc1);
            if (lane < dim) {
                dk[offset + lane] = ds * q0;
                dv[offset + lane] = weight * dy0;
            }
            if (second < dim) {
                dk[offset + second] = ds * q1;
                dv[offset + second] = weight * dy1;
            }
        } else {
            // Rescale the previous numerator and denominator when the maximum changes.
            const float next_max = fmaxf(maximum, score);
            const float correction = __expf(maximum - next_max);
            const float probability = __expf(score - next_max);
            const float weight = probability * mask;
            normalizer = fmaf(normalizer, correction, probability);
            acc0 = fmaf(weight, v0, correction * acc0);
            acc1 = fmaf(weight, v1, correction * acc1);
            maximum = next_max;
        }
    }

    if constexpr (!Backward) {
        const float reciprocal = begin == end ? 0.0f : 1.0f / normalizer;
        if (lane == 0) {
            stats_out[2 * row] = maximum;
            stats_out[2 * row + 1] = reciprocal;
        }
        acc0 *= reciprocal;
        acc1 *= reciprocal;
    }
    if (lane < dim) result[base + lane] = acc0;
    if (second < dim) result[base + second] = acc1;
}

void check_inputs(const torch::Tensor& q, const torch::Tensor& k,
                  const torch::Tensor& v, const torch::Tensor& ptr,
                  const torch::Tensor& dropout) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kFloat && q.dim() == 3 &&
                q.size(1) > 0 && q.size(2) > 0 && q.size(2) <= 64,
                "q must be CUDA FP32 [nodes, heads, head_dim], with head_dim in [1, 64]");
    for (const auto& tensor : {q, ptr, dropout}) {
        TORCH_CHECK(tensor.device() == q.device() && tensor.is_contiguous(),
                    "inputs must be contiguous and on the same CUDA device");
    }
    TORCH_CHECK(k.scalar_type() == at::kFloat && v.scalar_type() == at::kFloat &&
                k.dim() == 3 && k.sizes() == v.sizes() &&
                k.size(1) == q.size(1) && k.size(2) == q.size(2),
                "k and v must be CUDA FP32 [edges, heads, head_dim]");
    for (const auto& tensor : {k, v}) {
        TORCH_CHECK(tensor.device() == q.device() && tensor.stride(2) == 1 &&
                    tensor.stride(1) == q.size(2) && tensor.stride(0) <= INT_MAX,
                    "K/V require contiguous heads and a 32-bit edge stride");
        TORCH_CHECK(!tensor.size(0) ||
                    (tensor.size(0) - 1) * tensor.stride(0) + q.size(1) * q.size(2) <= INT_MAX,
                    "K/V offsets exceed 32-bit indexing");
    }
    TORCH_CHECK(ptr.scalar_type() == at::kInt && ptr.dim() == 1 &&
                ptr.size(0) == q.size(0) + 1, "expected an INT32 CSR row pointer");
    TORCH_CHECK(dropout.scalar_type() == at::kFloat && (dropout.numel() == 0 ||
                (dropout.dim() == 2 && dropout.size(0) == k.size(0) &&
                 dropout.size(1) == q.size(1))), "invalid dropout scale");
    TORCH_CHECK(q.numel() <= INT_MAX && k.numel() <= INT_MAX,
                "attention requires 32-bit tensor offsets");
}

std::vector<torch::Tensor> forward(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& ptr, const torch::Tensor& dropout) {
    check_inputs(q, k, v, ptr, dropout);
    const c10::cuda::CUDAGuard guard(q.device());
    auto output = torch::empty_like(q);
    const int rows = q.size(0) * q.size(1);
    auto stats = torch::empty({rows, 2}, q.options());
    if (rows) {
        const auto stream = at::cuda::getCurrentCUDAStream(q.get_device());
        attention_kernel<false><<<(rows + kWarpsPerBlock - 1) / kWarpsPerBlock,
                                  kWarpsPerBlock * kWarp, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), ptr.data_ptr<int>(),
            dropout.numel() ? dropout.data_ptr<float>() : nullptr, nullptr, nullptr,
            output.data_ptr<float>(), stats.data_ptr<float>(), nullptr, nullptr, nullptr,
            rows, q.size(1), q.size(2), k.stride(0), v.stride(0));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {output, stats};
}

std::vector<torch::Tensor> backward(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& ptr, const torch::Tensor& dropout, const torch::Tensor& dy,
    const torch::Tensor& output, const torch::Tensor& stats) {
    check_inputs(q, k, v, ptr, dropout);
    const int rows = q.size(0) * q.size(1);
    TORCH_CHECK(dy.device() == q.device() && dy.scalar_type() == at::kFloat &&
                dy.is_contiguous() && dy.sizes() == q.sizes() &&
                output.device() == q.device() && output.scalar_type() == at::kFloat &&
                output.is_contiguous() && output.sizes() == q.sizes() &&
                stats.device() == q.device() && stats.scalar_type() == at::kFloat &&
                stats.is_contiguous() && stats.dim() == 2 &&
                stats.size(0) == rows && stats.size(1) == 2,
                "invalid saved statistics, output or output gradient");
    const c10::cuda::CUDAGuard guard(q.device());
    auto dq = torch::empty_like(q);
    auto dk = torch::empty(k.sizes(), k.options());
    auto dv = torch::empty(v.sizes(), v.options());
    if (rows) {
        const auto stream = at::cuda::getCurrentCUDAStream(q.get_device());
        attention_kernel<true><<<(rows + kWarpsPerBlock - 1) / kWarpsPerBlock,
                                 kWarpsPerBlock * kWarp, 0, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), ptr.data_ptr<int>(),
            dropout.numel() ? dropout.data_ptr<float>() : nullptr, dy.data_ptr<float>(),
            output.data_ptr<float>(), dq.data_ptr<float>(), nullptr, stats.data_ptr<float>(),
            dk.data_ptr<float>(), dv.data_ptr<float>(), rows, q.size(1), q.size(2), k.stride(0), v.stride(0));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dq, dk, dv};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("forward", &forward);
    module.def("backward", &backward);
}
