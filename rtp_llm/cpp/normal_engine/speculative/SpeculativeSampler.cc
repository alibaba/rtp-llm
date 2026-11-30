#include "rtp_llm/cpp/normal_engine/speculative/SpeculativeSampler.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/utils/DebugUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#if USING_CUDA
#include <c10/cuda/CUDAStream.h>
#include "rtp_llm/cpp/normal_engine/speculative/MtpDevicePrepareKernels.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#endif

namespace rtp_llm {
namespace speculative {
namespace {

torch::Tensor getCachedConstantBoolVector(torch::Tensor& cached,
                                          bool           fill_value,
                                          int64_t        batch_size,
                                          const torch::Device& device) {
    if (!cached.defined() || cached.size(0) < batch_size || cached.device() != device) {
        const int64_t cap = std::max<int64_t>(batch_size, cached.defined() ? cached.size(0) : 0);
        const auto    opts = torch::TensorOptions().dtype(torch::kBool).device(device);
        cached             = fill_value ? torch::ones({cap}, opts) : torch::zeros({cap}, opts);
    }
    return cached.narrow(0, 0, batch_size);
}

torch::Tensor getCachedDummyUniforms(torch::Tensor& cached,
                                     int64_t        batch_size,
                                     int64_t        width,
                                     const torch::Device& device) {
    const int64_t needed = batch_size * width;
    if (!cached.defined() || cached.numel() < needed || cached.device() != device) {
        const int64_t cap = std::max<int64_t>(needed, cached.defined() ? cached.numel() : 0);
        cached            = torch::empty({cap}, torch::TensorOptions().dtype(torch::kFloat).device(device));
    }
    return cached.narrow(0, 0, needed).view({batch_size, width});
}

}  // namespace

FastTopKSamplerOutput FastTopKSampler::forward(const torch::Tensor& logits, int top_k) {
    FastTopKSamplerOutput output;

    if (top_k == 1) {
        if (!materialize_all_probs_) {
#if USING_CUDA
            if (logits.is_cuda()) {
                output.token_ids =
                    invokeFastArgmaxInt32(logits, c10::cuda::getCurrentCUDAStream(logits.device().index()).stream());
            } else
#endif
            {
                output.token_ids = torch::argmax(logits, -1, true).to(torch::kInt32);
            }
            output.token_ids_are_point_mass = true;
        } else {
            auto probs_logits               = logits.scalar_type() == torch::kFloat32 ? logits : logits.to(torch::kFloat32);
            output.token_ids                = torch::argmax(probs_logits, -1, true);
            output.all_probs                = torch::zeros_like(probs_logits).scatter_(-1, output.token_ids, 1.0);
            output.token_ids_are_point_mass = false;
        }
    } else {
        auto probs_logits               = logits.scalar_type() == torch::kFloat32 ? logits : logits.to(torch::kFloat32);
        auto draft_probs                = torch::softmax(probs_logits, -1);
        output.token_ids                = std::get<1>(torch::topk(draft_probs, top_k, -1));
        output.all_probs                = std::move(draft_probs);
        output.token_ids_are_point_mass = false;
    }

    if (d2t_map_.defined() && d2t_map_.numel() > 0) {
        int batch_size = output.token_ids.size(0);
        execMappingDraft2Target({output.token_ids, d2t_map_, batch_size, 0, 1});
    }
    output.token_ids = output.token_ids.to(torch::kInt32);

    return output;
}

SamplerOutput SpeculativeSampler::sampleDSparkDraft(const torch::Tensor& base_logits,
                                                    const torch::Tensor& anchors,
                                                    const torch::Tensor& temperature,
                                                    const torch::Tensor& markov_w1,
                                                    const torch::Tensor& markov_w2,
                                                    size_t               draft_vocab_size) const {
    RTP_LLM_PROFILE_SCOPE("speculative_sampler.sample_dspark_draft");
    RTP_LLM_CHECK_WITH_INFO(temperature.defined() && temperature.is_cuda() && temperature.is_contiguous()
                                && temperature.scalar_type() == torch::kFloat32 && temperature.dim() == 1,
                            "DSpARK draft temperatures must be contiguous CUDA FP32 [B]");
    const auto batch_size = temperature.numel();
    RTP_LLM_CHECK_WITH_INFO(base_logits.defined() && base_logits.is_cuda() && base_logits.is_contiguous()
                                && base_logits.scalar_type() == torch::kFloat32 && base_logits.dim() == 2
                                && base_logits.size(0) == batch_size * static_cast<int64_t>(propose_step_)
                                && base_logits.size(1) >= static_cast<int64_t>(draft_vocab_size),
                            "DSpARK C++ lm_head must emit contiguous CUDA FP32 [B*gamma,vocab_padded] logits with "
                            "vocab_padded >= draft vocab size");
    RTP_LLM_CHECK_WITH_INFO(anchors.defined() && anchors.is_cuda() && anchors.numel() == batch_size,
                            "DSpARK anchors must be a CUDA tensor with one token per request");

    auto previous_tokens = anchors.reshape({batch_size}).to(torch::kLong);
    auto all_probabilities =
        torch::empty({batch_size, static_cast<int64_t>(propose_step_), static_cast<int64_t>(draft_vocab_size)},
                     torch::TensorOptions().dtype(torch::kFloat32).device(base_logits.device()));
    std::vector<torch::Tensor> token_columns;
    token_columns.reserve(propose_step_);
    // lm_head shards are padded to a TP alignment before gather. Sampling
    // must ignore those synthetic tail columns just like the regular target
    // sampler ignores padded vocabulary rows.
    auto proposal_logits =
        base_logits.narrow(1, 0, draft_vocab_size)
            .view({batch_size, static_cast<int64_t>(propose_step_), static_cast<int64_t>(draft_vocab_size)});
    auto temperature_column = temperature.unsqueeze(1);

    for (int64_t step = 0; step < static_cast<int64_t>(propose_step_); ++step) {
        auto markov_embedding = markov_w1.index_select(0, previous_tokens);
        auto markov_bias      = torch::mm(markov_embedding, markov_w2.transpose(0, 1)).to(torch::kFloat32);
        auto logits           = proposal_logits.select(1, step) + markov_bias;

        // Draft q applies request temperature only. Materialize that exact
        // dense distribution once, sample from it with FlashInfer, and pass
        // the same q to rejection sampling. Request top-k/top-p stay target-side.
        logits.div_(temperature_column);
        auto sampling_probabilities = torch::softmax(logits, -1);
        auto sampled_draft_tokens   = execSampleFromProbs(sampling_probabilities).to(torch::kInt32);
        auto sampled_target_tokens  = sampled_draft_tokens;
        if (d2t_map_.defined()) {
            sampled_target_tokens = d2t_map_.index_select(0, sampled_draft_tokens.to(torch::kLong)).to(torch::kInt32);
        }
        all_probabilities.select(1, step).copy_(sampling_probabilities);
        token_columns.push_back(sampled_target_tokens);
        previous_tokens = sampled_target_tokens.to(torch::kLong);
    }

    SamplerOutput output;
    output.token_ids                = torch::stack(token_columns, 1).contiguous();
    output.all_probs                = std::move(all_probabilities);
    output.token_ids_are_point_mass = false;
    return output;
}

torch::Tensor dflashDraftProbabilities(const torch::Tensor& logits, const GenerateConfig& config) {
    TORCH_CHECK(logits.dim() == 2 && logits.size(1) > 0, "DFlash logits must be [tokens,vocab]");
    auto scores = logits.to(torch::kFloat32);
    // Greedy requests never read the sampling parameters, so settle them first:
    // the repo's own smoke load sends {temperature: 0, top_p: 0} and admission
    // accepts it (see case_runner.py).
    if (!config.stochastic() || config.temperature == 0.0f) {
        return torch::zeros_like(scores).scatter_(-1, scores.argmax(-1, true), 1.0);
    }
    // Admission lets unusable sampling parameters through: the OpenAI endpoint
    // passes top_p = 0 / > 1 through unchanged and is_positive_number accepts
    // inf temperatures. This function runs inside the engine loop thread, so
    // instead of failing the whole engine, normalize admission-tolerant values
    // the same way MtpExecutor::decodeStep sanitizes DSpARK temperatures: an
    // invalid temperature or top_p falls back to 1.0 (no temperature skew, no
    // nucleus cut) and a non-positive top_k means "no top-k filtering".
    constexpr float kMinDraftTemperature = 1.0e-6f;
    auto temperature =
        std::isfinite(config.temperature) && config.temperature > 0.0f ? config.temperature : 1.0f;
    // Tiny positive temperatures (e.g. denormals) survive the normalization
    // above but overflow scores/temperature to inf, which turns softmax into
    // NaN; multinomial on NaN then fails in the engine loop thread or samples
    // a garbage token. Apply the same floor as the DSpARK sanitize.
    temperature = std::max(temperature, kMinDraftTemperature);
    const auto top_k      = config.top_k > 0 ? config.top_k : 0;
    const auto top_p      = std::isfinite(config.top_p) && config.top_p > 0.0f && config.top_p <= 1.0f ? config.top_p : 1.0f;
    scores                = scores / temperature;
    torch::Tensor indices;
    if (top_k > 0 && top_k < scores.size(1)) {
        auto top = scores.topk(top_k, -1);
        scores   = std::get<0>(top);
        indices  = std::get<1>(top);
    }
    auto probabilities = torch::softmax(scores, -1);
    if (top_p < 1.0f) {
        auto sorted               = probabilities.sort(-1, /*descending=*/true);
        auto sorted_probabilities = std::get<0>(sorted);
        // Keep the token crossing the nucleus threshold, as in the reference.
        auto keep            = sorted_probabilities.cumsum(-1) - sorted_probabilities < config.top_p;
        sorted_probabilities = sorted_probabilities * keep;
        probabilities        = torch::zeros_like(probabilities).scatter_(-1, std::get<1>(sorted), sorted_probabilities);
        probabilities        = probabilities / probabilities.sum(-1, true);
    }
    if (indices.defined()) {
        probabilities = torch::zeros_like(logits, probabilities.options()).scatter_(-1, indices, probabilities);
    }
    return probabilities;
}

SamplerOutput SpeculativeSampler::sampleDFlashDraft(const torch::Tensor&                base_logits,
                                                    const std::list<GenerateStreamPtr>& streams,
                                                    size_t                              draft_vocab_size) const {
    RTP_LLM_PROFILE_SCOPE("speculative_sampler.sample_dflash_draft");
    const auto batch_size = static_cast<int64_t>(streams.size());
    TORCH_CHECK(!d2t_map_.defined(), "DFlash samples in the full target vocabulary");
    TORCH_CHECK(batch_size > 0 && propose_step_ > 0 && base_logits.dim() == 2
                    && base_logits.size(0) == batch_size * static_cast<int64_t>(propose_step_)
                    && base_logits.size(1) >= static_cast<int64_t>(draft_vocab_size),
                "DFlash logits must contain only mask rows: [B*gamma,vocab_padded]");
    auto logits =
        base_logits.narrow(1, 0, draft_vocab_size)
            .reshape({batch_size, static_cast<int64_t>(propose_step_), static_cast<int64_t>(draft_vocab_size)});
    std::vector<torch::Tensor> probability_rows;
    std::vector<torch::Tensor> token_rows;
    probability_rows.reserve(batch_size);
    token_rows.reserve(batch_size);
    bool    all_greedy = true;
    int64_t row        = 0;
    for (const auto& stream : streams) {
        TORCH_CHECK(stream->maxBatchSize() == 1 && !stream->hasNumBeams(),
                    "DFlash does not support tiled or beam sampling");
        const auto config = stream->generateConfig();
        // Greedy requests short-circuit inside dflashDraftProbabilities and
        // never read the sampling parameters, so only stochastic requests need
        // the admission-tolerant sanitize; mirror MtpExecutor::decodeStep's
        // DSpARK handling and log the substitution so a misconfigured client
        // stays visible to operators instead of failing silently.
        if (config->stochastic() && config->temperature != 0.0f) {
            if (!std::isfinite(config->temperature) || config->temperature < 0.0f) {
                RTP_LLM_LOG_WARNING("DFlash received invalid sampling temperature=%g for stream=%ld; using 1.0",
                                    config->temperature,
                                    stream->streamId());
                config->temperature = 1.0f;
            }
            if (config->top_k < 0) {
                RTP_LLM_LOG_WARNING("DFlash received invalid top_k=%d for stream=%ld; using 0",
                                    config->top_k,
                                    stream->streamId());
                config->top_k = 0;
            }
            if (!std::isfinite(config->top_p) || config->top_p <= 0.0f || config->top_p > 1.0f) {
                RTP_LLM_LOG_WARNING("DFlash received invalid top_p=%g for stream=%ld; using 1.0",
                                    config->top_p,
                                    stream->streamId());
                config->top_p = 1.0f;
            }
        }
        auto       probabilities = dflashDraftProbabilities(logits[row++], *config);
        const bool greedy       = !config->stochastic() || config->temperature == 0.0f;
        all_greedy                = all_greedy && greedy;
        torch::Tensor tokens;
        if (greedy) {
            tokens = probabilities.argmax(-1);
        } else {
            auto generator = stream->getGenerator();
            tokens         = torch::multinomial(probabilities,
                                        1,
                                        false,
                                        generator.defined() ? std::optional<at::Generator>(generator) : std::nullopt)
                         .squeeze(-1);
        }
        token_rows.push_back(tokens.to(torch::kInt32));
        probability_rows.push_back(std::move(probabilities));
    }
    SamplerOutput output;
    output.token_ids                = torch::stack(token_rows).contiguous();
    output.token_ids_are_point_mass = all_greedy;
    if (!all_greedy) {
        // Mixed batches retain explicit one-hot q for their greedy rows.
        output.all_probs = torch::stack(probability_rows).contiguous();
    }
    return output;
}

SpeculativeSamplerOutput SpeculativeSampler::forward(const SpeculativeSamplingParams& params,
                                                     SamplerOutput&                   draft_sampler_output,
                                                     SamplerOutput&                   target_sampler_output,
                                                     size_t                           effective_propose_step) {
    // TensorHolder release point (SpeculativeSampler): advances host tensors
    // staged for rejection sampling H2D in the previous forward.
    buffer_holder_.release();
    SpeculativeSamplerOutput sample_output;
    batchSample(sample_output, params, draft_sampler_output, target_sampler_output, effective_propose_step);

    return sample_output;
}

SpeculativeSamplerOutput SpeculativeSampler::forwardGreedyDirect(const SpeculativeSamplingParams& params,
                                                                 const torch::Tensor&             draft_token_ids,
                                                                 const torch::Tensor&             target_token_ids,
                                                                 size_t effective_propose_step) {
    return forwardGreedyDirectFused(
        params, draft_token_ids, target_token_ids, effective_propose_step, /*prepare_fixed_width_lm_idx=*/false, nullptr);
}

SpeculativeSamplerOutput SpeculativeSampler::forwardGreedyDirectFused(const SpeculativeSamplingParams& params,
                                                                      const torch::Tensor&             draft_token_ids,
                                                                      const torch::Tensor&             target_token_ids,
                                                                      size_t effective_propose_step,
                                                                      bool   prepare_fixed_width_lm_idx,
                                                                      torch::Tensor* out_lm_output_indexes) {
    RTP_LLM_PROFILE_SCOPE("speculative_sampler.forward_greedy_direct");
    buffer_holder_.release();

    SpeculativeSamplerOutput sample_output;
    const size_t active_propose_step = effective_propose_step > 0 ? effective_propose_step : propose_step_;
    RTP_LLM_CHECK_WITH_INFO(active_propose_step > 0, "SpeculativeSampler propose_step must be positive");
    const int64_t gamma = static_cast<int64_t>(active_propose_step);

    RTP_LLM_CHECK_WITH_INFO(target_token_ids.defined() && target_token_ids.dim() == 2 && target_token_ids.size(1) >= 1,
                            "forwardGreedyDirect expects 2D target_token_ids");
    RTP_LLM_CHECK_WITH_INFO(draft_token_ids.defined() && draft_token_ids.dim() == 2
                                && (draft_token_ids.size(1) == gamma || draft_token_ids.size(1) == gamma + 1),
                            "forwardGreedyDirect expects [B, propose_step] or [B, propose_step+1] draft_token_ids");

    const int64_t batch_size = draft_token_ids.size(0);
    RTP_LLM_CHECK_WITH_INFO(target_token_ids.size(0) == batch_size * (gamma + 1),
                            "forwardGreedyDirect target_token_ids rows %ld != B*(gamma+1) (%ld)",
                            target_token_ids.size(0),
                            batch_size * (gamma + 1));

    const torch::Device target_device = target_token_ids.device();
    const auto          i32_opts      = torch::TensorOptions().dtype(torch::kInt32).device(target_device);

    if (batch_size == 0) {
        sample_output.accept_tokens = torch::empty({0, gamma + 1}, i32_opts);
        sample_output.accept_len    = torch::empty({0}, i32_opts);
        if (prepare_fixed_width_lm_idx && out_lm_output_indexes != nullptr) {
            *out_lm_output_indexes = torch::empty({0}, i32_opts);
        }
        return sample_output;
    }

    RTP_LLM_CHECK_WITH_INFO(!params.force_accept.defined() || params.force_accept.numel() == batch_size,
                            "forwardGreedyDirect force_accept length mismatch");

    torch::Tensor draft_token_ids_d_t = draft_token_ids;
    if (draft_token_ids_d_t.device() != target_device) {
        buffer_holder_.hold_host(draft_token_ids_d_t);
        draft_token_ids_d_t = draft_token_ids_d_t.to(target_device, /*non_blocking=*/true);
    }
    if (draft_token_ids_d_t.scalar_type() != torch::kInt32) {
        draft_token_ids_d_t = draft_token_ids_d_t.to(torch::kInt32);
    }
    const bool row_major_cuda = target_device.is_cuda() && draft_token_ids_d_t.stride(1) == 1
                                && draft_token_ids_d_t.stride(0) >= draft_token_ids_d_t.size(1);
    if (!row_major_cuda) {
        draft_token_ids_d_t = draft_token_ids_d_t.contiguous();
    }

    torch::Tensor target_token_ids_d_t = target_token_ids;
    if (target_token_ids_d_t.scalar_type() != torch::kInt32) {
        target_token_ids_d_t = target_token_ids_d_t.to(torch::kInt32);
    }
    target_token_ids_d_t = target_token_ids_d_t.contiguous();

    bool has_force = false;
    bool all_force = false;
    if (params.force_accept.defined() && params.force_accept.numel() == batch_size) {
        auto        force_cpu = params.force_accept.is_cuda() ? params.force_accept.cpu() : params.force_accept;
        const bool* force_ptr = force_cpu.data_ptr<bool>();
        all_force             = true;
        for (int64_t i = 0; i < batch_size; ++i) {
            has_force = has_force || force_ptr[i];
            all_force = all_force && force_ptr[i];
        }
    }

#if USING_CUDA
    if (target_device.is_cuda()) {
        sample_output.accept_tokens = torch::empty({batch_size, gamma + 1}, i32_opts);
        sample_output.accept_len    = torch::empty({batch_size}, i32_opts);
        int32_t* lm_idx_ptr         = nullptr;
        if (prepare_fixed_width_lm_idx && out_lm_output_indexes != nullptr) {
            *out_lm_output_indexes = torch::empty({batch_size}, i32_opts);
            lm_idx_ptr             = out_lm_output_indexes->data_ptr<int32_t>();
        }
        torch::Tensor        force_mask;
        const torch::Tensor* force_mask_ptr = nullptr;
        if (has_force && !all_force) {
            force_mask = params.force_accept;
            if (force_mask.device() != target_device) {
                buffer_holder_.hold_host(force_mask);
                force_mask = force_mask.to(target_device, /*non_blocking=*/true);
            }
            if (force_mask.scalar_type() != torch::kBool) {
                force_mask = force_mask.to(torch::kBool);
            }
            force_mask     = force_mask.contiguous();
            force_mask_ptr = &force_mask;
        }
        c10::cuda::CUDAGuard guard(target_device);
        cudaStream_t         stream = at::cuda::getCurrentCUDAStream(target_device.index()).stream();
        mtp_device_kernels::invokeMtpGreedyAcceptAndPrepareDraftPrefill(draft_token_ids_d_t,
                                                                         target_token_ids_d_t,
                                                                         force_mask_ptr,
                                                                         all_force,
                                                                         sample_output.accept_tokens,
                                                                         sample_output.accept_len,
                                                                         lm_idx_ptr,
                                                                         lm_idx_ptr != nullptr ?
                                                                             static_cast<int32_t>(batch_size) :
                                                                             0,
                                                                         /*out_draft_prefill_input_ids=*/nullptr,
                                                                         /*cap_draft_input_ids=*/0,
                                                                         stream);
        return sample_output;
    }
#endif

    if (draft_token_ids_d_t.size(1) == gamma + 1) {
        draft_token_ids_d_t = draft_token_ids_d_t.slice(1, 1);
    }
    draft_token_ids_d_t = draft_token_ids_d_t.contiguous();

    const int64_t token_stride = target_token_ids_d_t.size(1);
    auto          target_2d    = target_token_ids_d_t.reshape({batch_size, gamma + 1, token_stride}).select(2, token_stride - 1);

    if (all_force) {
        auto target_bonus  = target_2d.select(1, gamma).unsqueeze(1);
        auto forced_tokens = torch::cat({draft_token_ids_d_t, target_bonus}, 1);
        forced_tokens.clamp_min_(0);
        sample_output.accept_tokens = std::move(forced_tokens);
        sample_output.accept_len    = torch::full({batch_size}, static_cast<int32_t>(gamma + 1), i32_opts);
        return sample_output;
    }

    // All-greedy acceptance ends at the first column where target argmax != draft token.
    auto cum_mismatch  = target_2d.narrow(1, 0, gamma).ne(draft_token_ids_d_t).cumsum(1, torch::kInt32);
    auto prefix_match  = cum_mismatch.eq(0);
    auto accept_len    = prefix_match.sum(torch::IntArrayRef{1}, /*keepdim=*/false, torch::kInt32) + 1;
    auto bool_opts     = torch::TensorOptions().dtype(torch::kBool).device(target_device);
    auto valid_mask    = torch::cat({torch::ones({batch_size, 1}, bool_opts), prefix_match}, 1);
    auto accept_tokens = torch::where(valid_mask, target_2d, torch::zeros({}, i32_opts));

    if (has_force) {
        auto force_mask = params.force_accept;
        if (force_mask.device() != target_device) {
            buffer_holder_.hold_host(force_mask);
            force_mask = force_mask.to(target_device, /*non_blocking=*/true);
        }
        auto target_bonus  = target_2d.select(1, gamma).unsqueeze(1);
        auto forced_tokens = torch::cat({draft_token_ids_d_t, target_bonus}, 1);
        accept_tokens      = torch::where(force_mask.unsqueeze(1).expand_as(accept_tokens), forced_tokens, accept_tokens);
        accept_len =
            torch::where(force_mask, torch::full_like(accept_len, static_cast<int32_t>(gamma + 1)), accept_len);
    }

    accept_tokens.clamp_min_(0);
    sample_output.accept_tokens = std::move(accept_tokens);
    sample_output.accept_len    = std::move(accept_len);
    return sample_output;
}

void SpeculativeSampler::batchSample(SpeculativeSamplerOutput&        sample_output,
                                     const SpeculativeSamplingParams& params,
                                     SamplerOutput&                   draft_sampler_output,
                                     SamplerOutput&                   target_sampler_output,
                                     size_t                           effective_propose_step) const {
    RTP_LLM_PROFILE_SCOPE("speculative_sampler.batchSample");
    const size_t  active_propose_step = effective_propose_step > 0 ? effective_propose_step : propose_step_;
    torch::Device target_device       = getTorchCudaDevice();

    const int batch_size = params.do_sample.size(0);

    auto draft_token_ids  = draft_sampler_output.token_ids;
    auto target_token_ids = target_sampler_output.token_ids;

    auto       draft_token_probs      = draft_sampler_output.all_probs;
    auto       target_token_probs     = target_sampler_output.all_probs;
    const bool draft_probs_point_mass = draft_sampler_output.token_ids_are_point_mass;

    buffer_holder_.hold_host(draft_token_ids);
    torch::Tensor draft_token_ids_d_t = draft_token_ids;
    if (!draft_token_ids_d_t.is_cuda() || draft_token_ids_d_t.device() != target_device) {
        draft_token_ids_d_t = draft_token_ids_d_t.to(target_device, /*non_blocking=*/true);
    } else if (!draft_token_ids_d_t.is_contiguous()) {
        draft_token_ids_d_t = draft_token_ids_d_t.contiguous();
    }

    auto target_token_ids_d_t = target_sampler_output.token_ids;
    if (!target_token_ids_d_t.is_cuda() || target_token_ids_d_t.device() != target_device) {
        buffer_holder_.hold_host(target_token_ids_d_t);
        target_token_ids_d_t = target_token_ids_d_t.to(target_device, /*non_blocking=*/true);
    }

    const auto& do_sample     = params.do_sample;
    const bool* do_sample_ptr = do_sample.data_ptr<bool>();
    bool        any_do_sample = false;
    bool        all_do_sample = batch_size > 0;
    for (int i = 0; i < batch_size; ++i) {
        any_do_sample = any_do_sample || do_sample_ptr[i];
        all_do_sample = all_do_sample && do_sample_ptr[i];
    }

    torch::Tensor do_sample_d;
    auto          rand_options = torch::TensorOptions().device(target_device).dtype(torch::kFloat);
    torch::Tensor uniform_samples_d;
    if (!any_do_sample) {
        do_sample_d = getCachedConstantBoolVector(cached_do_sample_false_, false, batch_size, target_device);
        uniform_samples_d =
            getCachedDummyUniforms(cached_dummy_uniforms_, batch_size, (int64_t)active_propose_step + 1, target_device);
    } else {
        if (all_do_sample) {
            do_sample_d = getCachedConstantBoolVector(cached_do_sample_true_, true, batch_size, target_device);
        } else {
            buffer_holder_.hold_host(do_sample);
            do_sample_d = do_sample.to(target_device, /*non_blocking=*/true);
        }
        uniform_samples_d = torch::rand({(long)batch_size, (long)active_propose_step + 1}, rand_options);
    }

    // Override per-stream uniform samples with seeded generator when random_seed is set,
    // ensuring deterministic acceptance for reproducible iter_count.
    if (any_do_sample) {
        int idx = 0;
        for (const auto& gen : params.generators) {
            if (idx < batch_size && do_sample_ptr[idx] && gen.defined()) {
                uniform_samples_d[idx] = torch::rand({(long)active_propose_step + 1}, gen, std::nullopt, rand_options);
            }
            idx++;
        }
    }

    auto draft_token_probs_d_t  = draft_token_probs;
    auto target_token_probs_d_t = target_token_probs;
    // invokeRejectionSampling writes every element of output_token_ids_d and
    // output_accepted_token_num_d, so uninitialized empty buffers avoid redundant
    // per-step cudaMemsetAsync zero-fills.
    torch::Tensor output_token_ids_d =
        torch::empty({(long)batch_size, (long)active_propose_step + 1},
                     torch::TensorOptions().device(target_device).dtype(torch::kInt32).requires_grad(false));
    torch::Tensor output_accepted_token_num_d = torch::empty(
        {(long)batch_size}, torch::TensorOptions().device(target_device).dtype(torch::kInt32).requires_grad(false));

    RTP_LLM_CHECK_WITH_INFO(draft_probs_point_mass
                                || (draft_token_probs_d_t.defined() && draft_token_probs_d_t.dim() == 3),
                            "draft probabilities must be [B, steps, vocab] unless token ids define a point mass");
    if (!draft_probs_point_mass && draft_token_probs_d_t.size(2) != target_token_probs_d_t.size(2)) {
        const int64_t target_vocab_size = target_token_probs_d_t.size(2);
        const int64_t num_spec          = draft_token_probs_d_t.size(1);

        // Reuse pre-allocated padding buffer to avoid per-forward GPU allocation.
        // Grow-only along batch / num_spec dims; vocab dim must match exactly.
        const bool need_realloc = !draft_probs_padding_buffer_.defined()
                                  || draft_probs_padding_buffer_.size(0) < (int64_t)batch_size
                                  || draft_probs_padding_buffer_.size(1) < num_spec
                                  || draft_probs_padding_buffer_.size(2) != target_vocab_size
                                  || draft_probs_padding_buffer_.dtype() != draft_token_probs_d_t.dtype()
                                  || draft_probs_padding_buffer_.device() != draft_token_probs_d_t.device();
        if (need_realloc) {
            const int64_t cap_b =
                std::max((int64_t)batch_size,
                         draft_probs_padding_buffer_.defined() ? draft_probs_padding_buffer_.size(0) : (int64_t)0);
            const int64_t cap_s = std::max(
                num_spec, draft_probs_padding_buffer_.defined() ? draft_probs_padding_buffer_.size(1) : (int64_t)0);
            draft_probs_padding_buffer_ =
                torch::zeros({cap_b, cap_s, target_vocab_size}, draft_token_probs_d_t.options());
        }

        auto draft_probs_padding = draft_probs_padding_buffer_.narrow(0, 0, (int64_t)batch_size).narrow(1, 0, num_spec);
        draft_probs_padding.zero_();
        if (d2t_map_.defined()) {
            draft_probs_padding.index_put_({torch::indexing::Slice(), torch::indexing::Slice(), d2t_map_},
                                           draft_token_probs_d_t);
        } else {
            // Full-vocabulary DFlash omits synthetic lm-head padding from q.
            // The target sampler retains padded columns, each with zero mass.
            RTP_LLM_CHECK_WITH_INFO(draft_token_probs_d_t.size(2) <= target_vocab_size,
                                    "draft vocabulary exceeds target vocabulary without a d2t map");
            draft_probs_padding.narrow(2, 0, draft_token_probs_d_t.size(2)).copy_(draft_token_probs_d_t);
        }
        draft_token_probs_d_t = draft_probs_padding;
    }

    {
        RTP_LLM_PROFILE_SCOPE("speculative_sampler.batchSample.execRejectionSampling");
        execRejectionSampling({
            draft_token_probs_d_t,
            draft_token_ids_d_t,
            uniform_samples_d,
            target_token_probs_d_t,
            target_token_ids_d_t,
            output_token_ids_d,
            output_accepted_token_num_d,
            do_sample_d,
            draft_probs_point_mass,
        });
    }

    RTP_LLM_PROFILE_SCOPE("speculative_sampler.batchSample.post_rejection_sampling");

    // forceSpAccept: override rejection sampling results for streams that requested
    // forced acceptance — accept all draft tokens plus the target bonus token.
    {
        const bool* force_ptr = params.force_accept.data_ptr<bool>();
        bool        has_force = false;
        bool        all_force = batch_size > 0;
        for (int i = 0; i < batch_size; ++i) {
            has_force = has_force || force_ptr[i];
            all_force = all_force && force_ptr[i];
        }
        if (has_force) {
            RTP_LLM_PROFILE_SCOPE("speculative_sampler.batchSample.post_rejection_sampling.forceSpAccept");
            // target_token_ids_d_t layout: [batch_size * (active_propose_step+1), token_stride]
            // Extract the bonus token at position active_propose_step for each batch item.
            int64_t token_stride = target_token_ids_d_t.size(1);
            auto    target_bonus_t =
                target_token_ids_d_t.reshape({(long)batch_size, (long)(active_propose_step + 1), token_stride});
            auto target_bonus = target_bonus_t.select(1, active_propose_step).select(1, token_stride - 1).unsqueeze(1);
            // forced_tokens: draft tokens [0..active_propose_step-1] + target bonus
            auto forced_tokens = torch::cat({draft_token_ids_d_t, target_bonus}, 1);
            if (all_force) {
                output_token_ids_d = std::move(forced_tokens);
                output_accepted_token_num_d = torch::full(
                    {(long)batch_size}, (int32_t)(active_propose_step + 1), output_accepted_token_num_d.options());
            } else {
                auto force_mask = params.force_accept;
                if (!force_mask.is_cuda() || force_mask.device() != target_device) {
                    buffer_holder_.hold_host(force_mask);
                    force_mask = force_mask.to(target_device, /*non_blocking=*/true);
                }
                auto force_mask_2d          = force_mask.unsqueeze(1).expand_as(output_token_ids_d);
                output_token_ids_d          = torch::where(force_mask_2d, forced_tokens, output_token_ids_d);
                output_accepted_token_num_d = torch::where(
                    force_mask,
                    torch::full_like(output_accepted_token_num_d, (int32_t)(active_propose_step + 1)),
                    output_accepted_token_num_d);
            }
        }
    }

    // use async sample here, we assume accept all tokens
    // so we need to reset -1 to 0 in output_token_ids_d
    output_token_ids_d.clamp_min_(0);
    sample_output.accept_tokens = output_token_ids_d;
    sample_output.accept_len    = output_accepted_token_num_d;
}

}  // namespace speculative
}  // namespace rtp_llm
