#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cstdint>

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <vector>
#include <time.h>
// util
#include <curand_kernel.h>
#include <cub/cub.cuh>


template <typename scalar_t>
__global__ void computation_aware_forward_tgat_cuda_kernel(// temporal
                    torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> src_edges,
                    torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> dst_edges,
                    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> input_feat,
                    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> output,
                    int dim,
                    int edge_num
);

template <typename scalar_t, bool UniqueSourceRows>
__global__ void computation_aware_backward_tgat_cuda_kernel(// temporal
                    torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> src_edges,
                    torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> dst_edges,
                    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> d_input,
                    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> d_output,
                    int dim,
                    int edge_num
);

/**************************************************************  Forward cuda ******************************************************************************* */
std::vector<torch::Tensor> computation_aware_forward_tgat_cuda(// temporal
    torch::Tensor src_edges,
    torch::Tensor dst_edges,
    torch::Tensor input_feat,
    int dst_num,
    int aggNodePB,
    int aggFeat
)
{   
    int dim = input_feat.size(1);// 128
    auto output = torch::zeros({dst_num, dim}, torch::kCUDA);// 7882 * 100
    const dim3 threads(aggFeat, aggNodePB);// 32, 8
    int edge_num = src_edges.size(0);// 1882
    const dim3 blocks((dim+threads.x-1)/threads.x, (edge_num+threads.y-1)/threads.y);// cover all edges

    // float agg_start_time = clock();
    
    // const int numBlocks = dst_num;
    AT_DISPATCH_FLOATING_TYPES(input_feat.scalar_type(), "computation_aware_forward_tgat_cuda_kernel", ([&] {
                                    computation_aware_forward_tgat_cuda_kernel<scalar_t><<<blocks, threads>>>(
                                        src_edges.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
                                        dst_edges.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
                                        input_feat.packed_accessor32<float,2,torch::RestrictPtrTraits>(),
                                        output.packed_accessor32<float,2,torch::RestrictPtrTraits>(), 
                                        dim,
                                        edge_num
                                    );
                                }));
    // kernel<<<grids, blocks>>>();
    // float agg_end_time = clock();

    // printf("mm time:%f;agg time:%f\n",(mm_end_time-mm_start_time),(agg_end_time-agg_start_time));
    return {output};
}

/**************************************************************  Forward Kernel ******************************************************************************* */
template <typename scalar_t>
__global__ void computation_aware_forward_tgat_cuda_kernel(// temporal
                    torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> src_edges,
                    torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> dst_edges,
                    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> input_feat,
                    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> output,
                    int dim,
                    int edge_num
)
{
    int current_dst_id = blockIdx.y * blockDim.y + threadIdx.y;// 0~8

    int feat_id = blockIdx.x * blockDim.x + threadIdx.x;// 0~31

    if((current_dst_id>=edge_num) || (feat_id>=dim)){
        return;
    }
    // global memory
    if(current_dst_id<edge_num){
        atomicAdd(&output[src_edges[current_dst_id]][feat_id], 
                input_feat[dst_edges[current_dst_id]][feat_id]);
    }
}

// One warp handles an edge. A lane transfers four adjacent FP32 features.
__global__ void tgat_backward_vector_kernel(
    const long* __restrict__ dst_rows, const long* __restrict__ src_rows,
    const float4* __restrict__ upstream, float4* __restrict__ gradient,
    int vectors_per_row, int edge_count) {
    const int edge = blockIdx.y * blockDim.y + threadIdx.y;
    const int feature = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge < edge_count && feature < vectors_per_row) {
        gradient[src_rows[edge] * vectors_per_row + feature] =
            upstream[dst_rows[edge] * vectors_per_row + feature];
    }
}

/**************************************************************  backward cuda  ******************************************************************************* */
std::vector<torch::Tensor> computation_aware_backward_tgat_cuda(// temporal
    torch::Tensor src_edges,
    torch::Tensor dst_edges,
    torch::Tensor d_input,
    int src_nodes,
    int aggNodePB,
    int aggFeat,
    bool unique_source_rows,
    bool vector_io
)
{   
    const int dim = d_input.size(1);
    auto d_output = torch::zeros({src_nodes, dim}, d_input.options());
    const int edge_num = src_edges.size(0);
    if (edge_num == 0) return {d_output};

    const dim3 threads(aggFeat, aggNodePB);
    const dim3 blocks((dim + threads.x - 1) / threads.x,
                      (edge_num + threads.y - 1) / threads.y);
    const auto stream = at::cuda::getCurrentCUDAStream(d_input.get_device());
    if (unique_source_rows && vector_io && dim % 4 == 0 &&
        reinterpret_cast<uintptr_t>(d_input.data_ptr()) % alignof(float4) == 0) {
        const int vectors_per_row = dim / 4;
        const dim3 vector_threads(32, 8);
        const dim3 vector_blocks((vectors_per_row + 31) / 32, (edge_num + 7) / 8);
        tgat_backward_vector_kernel<<<vector_blocks, vector_threads, 0, stream>>>(
            src_edges.data_ptr<long>(), dst_edges.data_ptr<long>(),
            reinterpret_cast<const float4*>(d_input.data_ptr<float>()),
            reinterpret_cast<float4*>(d_output.data_ptr<float>()),
            vectors_per_row, edge_num);
        return {d_output};
    }
    auto launch = [&](auto unique_tag) {
        computation_aware_backward_tgat_cuda_kernel<float, decltype(unique_tag)::value>
            <<<blocks, threads, 64 * sizeof(float), stream>>>(
                src_edges.packed_accessor32<long, 1, torch::RestrictPtrTraits>(),
                dst_edges.packed_accessor32<long, 1, torch::RestrictPtrTraits>(),
                d_input.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
                d_output.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
                dim, edge_num);
    };
    if (unique_source_rows) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
    return {d_output};
}

/**************************************************************  backward kernel  ******************************************************************************* */
template <typename scalar_t, bool UniqueSourceRows>
__global__ void computation_aware_backward_tgat_cuda_kernel(// temporal
                    torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> src_edges,
                    torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> dst_edges,
                    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> d_input,
                    torch::PackedTensorAccessor32<float,2,torch::RestrictPtrTraits> d_output,
                    int dim,
                    int edge_num
)
{
    int current_dst_id = blockIdx.y * blockDim.y + threadIdx.y;
    int feat_id = blockIdx.x * blockDim.x + threadIdx.x;
    if((current_dst_id>=edge_num) || (feat_id>=dim)){
        return;
    }
    const auto source_row = dst_edges[current_dst_id];
    const float gradient = d_input[src_edges[current_dst_id]][feat_id];
    if constexpr (UniqueSourceRows) {
        d_output[source_row][feat_id] = gradient;
    } else {
        atomicAdd(&d_output[source_row][feat_id], gradient);
    }
}
