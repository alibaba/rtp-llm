#include <ATen/cuda/CUDAContext.h>
#include "rtp_llm/models_py/bindings/cuda/GroupTopKOp.h"
#include <c10/cuda/CUDAGuard.h>

namespace rtp_llm {

GroupTopKOp::GroupTopKOp() {}

void GroupTopKOp::forward(torch::Tensor&       topk_values,
                          torch::Tensor&       topk_indices,
                          torch::Tensor const& scores,
                          torch::Tensor const& scores_with_bias,
                          int64_t              n_group,
                          int64_t              topk_group,
                          int64_t              topk,
                          bool                 renormalize,
                          double               routed_scaling_factor) {
    auto    data_type   = scores_with_bias.scalar_type();
    auto    input_size  = scores_with_bias.sizes();
    int64_t num_tokens  = input_size[0];
    int64_t num_experts = input_size[1];

    torch::Tensor group_scores =
        torch::empty({num_tokens, n_group}, torch::dtype(torch::kFloat32).device(torch::kCUDA));

    auto stream = c10::cuda::getCurrentCUDAStream(scores_with_bias.get_device());

    switch (topk_indices.scalar_type()) {
        case torch::kInt64:
            invokeNoAuxTc<float, int64_t>(reinterpret_cast<float*>(scores.mutable_data_ptr()),
                                          reinterpret_cast<float*>(group_scores.mutable_data_ptr()),
                                          reinterpret_cast<float*>(topk_values.mutable_data_ptr()),
                                          reinterpret_cast<int64_t*>(topk_indices.mutable_data_ptr()),
                                          reinterpret_cast<float*>(scores_with_bias.data_ptr()),
                                          num_tokens,
                                          num_experts,
                                          n_group,
                                          topk_group,
                                          topk,
                                          renormalize,
                                          routed_scaling_factor,
                                          stream);
            break;
        case torch::kInt32:
            invokeNoAuxTc<float, int32_t>(reinterpret_cast<float*>(scores.mutable_data_ptr()),
                                          reinterpret_cast<float*>(group_scores.mutable_data_ptr()),
                                          reinterpret_cast<float*>(topk_values.mutable_data_ptr()),
                                          reinterpret_cast<int32_t*>(topk_indices.mutable_data_ptr()),
                                          reinterpret_cast<float*>(scores_with_bias.data_ptr()),
                                          num_tokens,
                                          num_experts,
                                          n_group,
                                          topk_group,
                                          topk,
                                          renormalize,
                                          routed_scaling_factor,
                                          stream);
            break;
        default:
            // Handle other data types
            throw std::invalid_argument("Invalid dtype, only supports float16, float32, and bfloat16");
            break;
    }
    return;
}

void GroupTopKOp::forwardFusedSigmoid(torch::Tensor&       topk_values,
                                      torch::Tensor&       topk_indices,
                                      torch::Tensor const& router_logits,
                                      torch::Tensor const& correction_bias,
                                      int64_t              topk,
                                      bool                 renormalize,
                                      double               routed_scaling_factor) {
    TORCH_CHECK(router_logits.is_cuda() && router_logits.is_contiguous(),
                "fused sigmoid top-k requires contiguous CUDA router logits");
    TORCH_CHECK(router_logits.scalar_type() == torch::kFloat32,
                "fused sigmoid top-k requires FP32 router logits");
    TORCH_CHECK(router_logits.dim() == 2 && router_logits.size(1) == 896 && topk == 16,
                "fused sigmoid top-k only supports [tokens, 896] logits and topk=16");
    TORCH_CHECK(router_logits.size(0) > 0, "fused sigmoid top-k requires at least one token");
    TORCH_CHECK(correction_bias.is_cuda() && correction_bias.is_contiguous()
                    && correction_bias.scalar_type() == torch::kFloat32 && correction_bias.numel() == 896,
                "fused sigmoid top-k requires a contiguous FP32 [896] correction bias");
    TORCH_CHECK(correction_bias.get_device() == router_logits.get_device(),
                "fused sigmoid top-k logits and correction bias must use the same device");
    TORCH_CHECK(topk_values.is_cuda() && topk_values.is_contiguous()
                    && topk_values.scalar_type() == torch::kFloat32
                    && topk_values.dim() == 2 && topk_values.size(0) == router_logits.size(0)
                    && topk_values.size(1) == topk,
                "fused sigmoid top-k values must be contiguous CUDA FP32");
    TORCH_CHECK(topk_indices.is_cuda() && topk_indices.is_contiguous(),
                "fused sigmoid top-k indices must be contiguous CUDA tensors");
    TORCH_CHECK(topk_indices.sizes() == topk_values.sizes()
                    && topk_indices.get_device() == router_logits.get_device()
                    && topk_values.get_device() == router_logits.get_device(),
                "fused sigmoid top-k outputs must match [tokens, topk] on the input device");

    const c10::cuda::CUDAGuard guard(router_logits.device());
    int64_t const num_tokens = router_logits.size(0);
    auto stream = c10::cuda::getCurrentCUDAStream(router_logits.get_device());
    switch (topk_indices.scalar_type()) {
        case torch::kInt64:
            invokeFusedSigmoidTopk<int64_t>(reinterpret_cast<float const*>(router_logits.data_ptr()),
                                            reinterpret_cast<float const*>(correction_bias.data_ptr()),
                                            topk_values.mutable_data_ptr<float>(),
                                            topk_indices.mutable_data_ptr<int64_t>(),
                                            num_tokens,
                                            896,
                                            topk,
                                            renormalize,
                                            routed_scaling_factor,
                                            stream);
            break;
        case torch::kInt32:
            invokeFusedSigmoidTopk<int32_t>(reinterpret_cast<float const*>(router_logits.data_ptr()),
                                            reinterpret_cast<float const*>(correction_bias.data_ptr()),
                                            topk_values.mutable_data_ptr<float>(),
                                            topk_indices.mutable_data_ptr<int32_t>(),
                                            num_tokens,
                                            896,
                                            topk,
                                            renormalize,
                                            routed_scaling_factor,
                                            stream);
            break;
        default:
            TORCH_CHECK(false, "fused sigmoid top-k indices must be int32 or int64");
    }
}


void fusedRouterTopkAndPack(const torch::Tensor&              combined,
                            const torch::Tensor&              correction_bias,
                            const torch::Tensor&              shared_in,
                            torch::Tensor&                    out_fp8,
                            torch::Tensor&                    out_sf,
                            torch::Tensor&                    out_indices,
                            torch::Tensor&                    out_weights,
                            torch::Tensor&                    shared_out,
                            const c10::optional<torch::Tensor>& valid_mask,
                            bool                              renormalize,
                            double                            scaling_factor,
                            bool                              enable_pdl) {
    TORCH_CHECK(combined.is_cuda() && combined.dim() == 2 && combined.stride(1) == 1
                    && combined.scalar_type() == torch::kFloat32,
                "fused_router_topk_and_pack requires row-major CUDA FP32 combined tensor");
    int64_t const M     = combined.size(0);
    int64_t const n_exp = correction_bias.numel();
    TORCH_CHECK(n_exp == 896 && correction_bias.is_cuda() && correction_bias.is_contiguous()
                    && correction_bias.scalar_type() == torch::kFloat32
                    && correction_bias.device() == combined.device(),
                "fused_router_topk_and_pack requires contiguous CUDA FP32 [896] bias");
    int64_t const n_lat = out_fp8.size(1);
    TORCH_CHECK(out_fp8.is_cuda() && out_fp8.dim() == 2 && out_fp8.stride(1) == 1
                    && out_fp8.size(0) == M && n_lat > 0 && n_lat % 128 == 0
                    && out_fp8.scalar_type() == torch::kFloat8_e4m3fn
                    && out_fp8.device() == combined.device(),
                "fused_router_topk_and_pack requires row-major CUDA FP8 [M, N_lat] (N_lat % 128 == 0)");
    TORCH_CHECK(combined.size(1) == n_exp + n_lat,
                "combined width must equal num_experts + latent_dim");
    TORCH_CHECK(out_sf.is_cuda() && out_sf.dim() == 2 && out_sf.stride(1) == 1
                    && out_sf.size(0) == M && out_sf.size(1) == n_lat / 128
                    && out_sf.scalar_type() == torch::kInt32
                    && out_sf.device() == combined.device(),
                "out_sf must be row-major CUDA int32 [M, N_lat / 128]");
    TORCH_CHECK(out_weights.is_cuda() && out_weights.dim() == 2 && out_weights.stride(1) == 1
                    && out_weights.size(0) == M && out_weights.size(1) == 16
                    && out_weights.scalar_type() == torch::kFloat32
                    && out_weights.device() == combined.device(),
                "out_weights must be row-major CUDA FP32 [M, 16]");
    TORCH_CHECK(out_indices.is_cuda() && out_indices.dim() == 2 && out_indices.stride(1) == 1
                    && out_indices.size(0) == M && out_indices.size(1) == 16
                    && out_indices.scalar_type() == torch::kInt64
                    && out_indices.device() == combined.device(),
                "out_indices must be row-major CUDA int64 [M, 16]");
    TORCH_CHECK(shared_in.is_cuda() && shared_in.dim() == 2 && shared_in.stride(1) == 1
                    && shared_in.size(0) == M && shared_in.size(1) == 2 * n_lat
                    && shared_in.scalar_type() == torch::kBFloat16
                    && shared_in.device() == combined.device(),
                "shared_in must be row-major CUDA BF16 [M, 2 * N_lat]");
    TORCH_CHECK(shared_out.is_cuda() && shared_out.dim() == 2 && shared_out.stride(1) == 1
                    && shared_out.size(0) == M && shared_out.size(1) == 2 * n_lat
                    && shared_out.scalar_type() == torch::kBFloat16
                    && shared_out.device() == combined.device(),
                "shared_out must be row-major CUDA BF16 [M, 2 * N_lat]");
    bool const* mask_ptr = nullptr;
    if (valid_mask.has_value() && valid_mask->defined()) {
        auto const& vm = *valid_mask;
        TORCH_CHECK(vm.is_cuda() && vm.dim() == 1 && vm.is_contiguous() && vm.size(0) == M
                        && vm.scalar_type() == torch::kBool && vm.device() == combined.device(),
                    "valid_mask must be contiguous CUDA bool [M]");
        mask_ptr = vm.data_ptr<bool>();
    }
    if (M == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(combined.device());
    auto const*                props      = at::cuda::getCurrentDeviceProperties();
    bool const                 use_pdl    = enable_pdl && props->major >= 9;
    auto                       stream     = c10::cuda::getCurrentCUDAStream(combined.get_device());
    invokeFusedRouterTopkAndPack896_16(combined.data_ptr<float>(),
                                       correction_bias.data_ptr<float>(),
                                       shared_in.data_ptr(),
                                       reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
                                       out_sf.mutable_data_ptr<int32_t>(),
                                       out_weights.mutable_data_ptr<float>(),
                                       out_indices.mutable_data_ptr<int64_t>(),
                                       shared_out.mutable_data_ptr(),
                                       mask_ptr,
                                       M,
                                       n_lat,
                                       combined.stride(0),
                                       shared_in.stride(0),
                                       out_fp8.stride(0),
                                       out_sf.stride(0),
                                       out_weights.stride(0),
                                       out_indices.stride(0),
                                       shared_out.stride(0),
                                       renormalize,
                                       static_cast<float>(scaling_factor),
                                       use_pdl,
                                       stream);
}

void registerGroupTopKOp(const pybind11::module& m) {
    pybind11::class_<GroupTopKOp>(m, "GroupTopKOp")
        .def(pybind11::init<>())
        .def("forward",
             &GroupTopKOp::forward,
             pybind11::arg("topk_values"),
             pybind11::arg("topk_indices"),
             pybind11::arg("scores"),
             pybind11::arg("scores_with_bias"),
             pybind11::arg("n_group"),
             pybind11::arg("topk_group"),
             pybind11::arg("topk"),
             pybind11::arg("renormalize"),
             pybind11::arg("routed_scaling_factor"))
        .def("forward_fused_sigmoid",
             &GroupTopKOp::forwardFusedSigmoid,
             pybind11::arg("topk_values"),
             pybind11::arg("topk_indices"),
             pybind11::arg("router_logits"),
             pybind11::arg("correction_bias"),
             pybind11::arg("topk"),
             pybind11::arg("renormalize"),
             pybind11::arg("routed_scaling_factor"));

}
}  // namespace rtp_llm