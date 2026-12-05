#include "rtp_llm/cpp/cuda_graph/cuda_graph_utils.h"
#include <iostream>
#include <utility>

namespace rtp_llm {

torch::Tensor collectQsaHostRowErrors(const torch_ext::PyModelInputs& inputs, int64_t rows) {
    torch::Tensor result;
    const auto add = [&](const torch_ext::PyAttentionInputs& group) {
        if (!group.qsa_host_row_errors.defined()) {
            return;
        }
        const auto errors = group.qsa_host_row_errors.narrow(0, 0, rows);
        result = result.defined() ? torch::maximum(result, errors) : errors.clone();
    };
    if (inputs.attention_inputs_by_tag.empty()) {
        add(inputs.attention_inputs);
    } else {
        for (const auto& [tag, group] : inputs.attention_inputs_by_tag) {
            add(group);
        }
    }
    return result;
}

void refreshQsaHostReplayInputs(const torch_ext::PyAttentionInputs& source, torch_ext::PyAttentionInputs& capture) {
    auto& pages = capture.qsa_host_pages;
    auto& generations = capture.qsa_host_row_generations;
    auto& cache_slots = capture.qsa_host_cache_slots;
    const auto& incoming_pages = source.qsa_host_pages;
    const auto& incoming_generations = source.qsa_host_row_generations;
    const auto& incoming_cache_slots = source.qsa_host_cache_slots;
    auto& banks = capture.linear_work_banks;
    const auto& incoming_banks = source.linear_work_banks;
    if (banks.defined()) {
        banks.fill_(-1);
        if (incoming_banks.defined()) {
            TORCH_CHECK(incoming_banks.dim() == 2 && incoming_banks.size(1) == 2
                            && incoming_banks.size(0) <= banks.size(0)
                            && incoming_banks.device() == banks.device()
                            && incoming_banks.scalar_type() == banks.scalar_type(),
                        "invalid private LINEAR replay bank table");
            banks.narrow(0, 0, incoming_banks.size(0)).copy_(incoming_banks, true);
        }
    } else {
        TORCH_CHECK(!incoming_banks.defined(), "private LINEAR banks require capture-side storage");
    }
    if (capture.qsa_host_row_errors.defined()) {
        capture.qsa_host_row_errors.zero_();
    }
    if (!pages.defined()) {
        TORCH_CHECK(!incoming_pages.defined(), "QSA Host pages require capture-side storage");
        return;
    }
    if (incoming_pages.defined()) {
        TORCH_CHECK(incoming_pages.dim() == 3 && incoming_pages.size(0) <= pages.size(0)
                        && incoming_pages.size(1) <= pages.size(1) && incoming_pages.size(2) == pages.size(2)
                        && incoming_pages.device() == pages.device() && incoming_pages.scalar_type() == pages.scalar_type()
                        && incoming_generations.defined() && incoming_generations.dim() == 1
                        && incoming_generations.size(0) == incoming_pages.size(0)
                        && incoming_generations.device() == generations.device()
                        && incoming_generations.scalar_type() == generations.scalar_type(),
                    "QSA Host replay metadata exceeds capture capacity or has an invalid layout");
    } else {
        TORCH_CHECK(!incoming_generations.defined(), "QSA Host replay generation has no page directory");
    }
    pages.zero_();
    generations.zero_();
    if (cache_slots.defined()) {
        cache_slots.fill_(-1);
    }
    if (incoming_pages.defined()) {
        pages.narrow(0, 0, incoming_pages.size(0)).narrow(1, 0, incoming_pages.size(1)).copy_(incoming_pages, true);
        generations.narrow(0, 0, incoming_generations.size(0)).copy_(incoming_generations, true);
        if (cache_slots.defined() && incoming_cache_slots.defined()) {
            TORCH_CHECK(incoming_cache_slots.dim() == 1
                            && incoming_cache_slots.size(0) == incoming_pages.size(0)
                            && incoming_cache_slots.device() == cache_slots.device()
                            && incoming_cache_slots.scalar_type() == cache_slots.scalar_type(),
                        "QSA Host replay cache slots exceed capture capacity or have an invalid layout");
            cache_slots.narrow(0, 0, incoming_cache_slots.size(0)).copy_(incoming_cache_slots, true);
        }
    }
}

void refreshTaggedAttentionInputs(torch_ext::PyModelInputs& inputs) {
    for (auto& [tag, tagged_inputs] : inputs.attention_inputs_by_tag) {
        (void)tag;
        auto kernel_block_id                          = tagged_inputs.kv_cache_kernel_block_id;
        auto kernel_block_id_device                   = tagged_inputs.kv_cache_kernel_block_id_device;
        auto block_id                                 = tagged_inputs.kv_cache_block_id;
        auto block_id_device                          = tagged_inputs.kv_cache_block_id_device;
        auto host_pages                               = tagged_inputs.qsa_host_pages;
        auto host_generations                         = tagged_inputs.qsa_host_row_generations;
        auto host_cache_slots                         = tagged_inputs.qsa_host_cache_slots;
        auto host_cache_slot_capacity                 = tagged_inputs.qsa_host_cache_slot_capacity;
        auto linear_banks                             = tagged_inputs.linear_work_banks;
        auto host_errors                              = tagged_inputs.qsa_host_row_errors;
        tagged_inputs                                 = inputs.attention_inputs;
        tagged_inputs.kv_cache_kernel_block_id        = std::move(kernel_block_id);
        tagged_inputs.kv_cache_kernel_block_id_device = std::move(kernel_block_id_device);
        tagged_inputs.kv_cache_block_id               = std::move(block_id);
        tagged_inputs.kv_cache_block_id_device        = std::move(block_id_device);
        tagged_inputs.qsa_host_pages                  = std::move(host_pages);
        tagged_inputs.qsa_host_row_generations        = std::move(host_generations);
        tagged_inputs.qsa_host_cache_slots            = std::move(host_cache_slots);
        tagged_inputs.qsa_host_cache_slot_capacity    = host_cache_slot_capacity;
        tagged_inputs.linear_work_banks               = std::move(linear_banks);
        tagged_inputs.qsa_host_row_errors             = std::move(host_errors);
    }
}

// Helper function to print tensor info and data
void printTensorInfo(const std::string& name, const torch::Tensor& tensor, int max_print_size) {
    std::cout << "  " << name << ": defined=" << tensor.defined();
    if (tensor.defined()) {
        std::cout << ", shape=[";
        for (int i = 0; i < tensor.dim(); i++) {
            std::cout << tensor.size(i);
            if (i < tensor.dim() - 1)
                std::cout << ", ";
        }
        std::cout << "], is_cuda=" << tensor.is_cuda();
        if (!tensor.is_cuda()) {
            std::cout << ", is_pinned=" << tensor.is_pinned();
        }
        // Print data content
        if (tensor.numel() > 0) {
            auto cpu_tensor = tensor.cpu();
            int  print_size = std::min(static_cast<int>(cpu_tensor.numel()), max_print_size);
            std::cout << ", data=[";
            auto dtype = cpu_tensor.scalar_type();
            for (int i = 0; i < print_size; i++) {
                if (dtype == torch::kInt32 || dtype == torch::kInt) {
                    std::cout << cpu_tensor.data_ptr<int>()[i];
                } else if (dtype == torch::kInt64 || dtype == torch::kLong) {
                    std::cout << cpu_tensor.data_ptr<int64_t>()[i];
                } else if (dtype == torch::kFloat32 || dtype == torch::kFloat) {
                    std::cout << cpu_tensor.data_ptr<float>()[i];
                } else if (dtype == torch::kFloat16 || dtype == torch::kHalf) {
                    std::cout << static_cast<float>(cpu_tensor.data_ptr<at::Half>()[i]);
                } else {
                    std::cout << "?";
                }
                if (i < print_size - 1)
                    std::cout << ", ";
            }
            if (cpu_tensor.numel() > print_size)
                std::cout << ", ...";
            std::cout << "]";
        }
    }
    std::cout << std::endl;
}

// Helper function to print all PyModelInputs content
void debugPrintPyModelInputs(const torch_ext::PyModelInputs& inputs) {
    std::cout << "========== PyModelInputs Debug Info ==========" << std::endl;

    std::cout << "--- input_ids ---" << std::endl;
    std::cout << "  defined: " << inputs.input_ids.defined() << std::endl;
    if (inputs.input_ids.defined()) {
        std::cout << "  shape: [";
        for (int i = 0; i < inputs.input_ids.dim(); i++) {
            std::cout << inputs.input_ids.size(i);
            if (i < inputs.input_ids.dim() - 1)
                std::cout << ", ";
        }
        std::cout << "]" << std::endl;
        std::cout << "  dtype: " << inputs.input_ids.dtype() << std::endl;
        std::cout << "  device: " << inputs.input_ids.device() << std::endl;
        std::cout << "  is_cuda: " << inputs.input_ids.is_cuda() << std::endl;
        std::cout << "  is_pinned: " << inputs.input_ids.is_pinned() << std::endl;
        // Print data content
        if (inputs.input_ids.numel() > 0) {
            auto input_ids_cpu = inputs.input_ids.cpu();
            int  print_size    = std::min(static_cast<int>(input_ids_cpu.numel()), 20);
            std::cout << "  data (first " << print_size << " elements): [";
            for (int i = 0; i < print_size; i++) {
                std::cout << input_ids_cpu.data_ptr<int>()[i];
                if (i < print_size - 1)
                    std::cout << ", ";
            }
            std::cout << "]" << std::endl;
        }
    }

    std::cout << "--- input_hiddens ---" << std::endl;
    std::cout << "  defined: " << inputs.input_hiddens.defined() << std::endl;
    if (inputs.input_hiddens.defined()) {
        std::cout << "  shape: [";
        for (int i = 0; i < inputs.input_hiddens.dim(); i++) {
            std::cout << inputs.input_hiddens.size(i);
            if (i < inputs.input_hiddens.dim() - 1)
                std::cout << ", ";
        }
        std::cout << "]" << std::endl;
        std::cout << "  dtype: " << inputs.input_hiddens.dtype() << std::endl;
        std::cout << "  device: " << inputs.input_hiddens.device() << std::endl;
        std::cout << "  is_cuda: " << inputs.input_hiddens.is_cuda() << std::endl;
        std::cout << "  is_pinned: " << inputs.input_hiddens.is_pinned() << std::endl;
    }

    std::cout << "--- attention_inputs ---" << std::endl;
    std::cout << "  is_prefill: " << inputs.attention_inputs.is_prefill << std::endl;

    printTensorInfo("prefix_lengths", inputs.attention_inputs.prefix_lengths);
    printTensorInfo("sequence_lengths", inputs.attention_inputs.sequence_lengths);
    printTensorInfo("input_lengths", inputs.attention_inputs.input_lengths);
    printTensorInfo("kv_cache_block_id", inputs.attention_inputs.kv_cache_block_id, 40);
    printTensorInfo("kv_cache_block_id_device", inputs.attention_inputs.kv_cache_block_id_device, 40);
    printTensorInfo("cu_seqlens_device", inputs.attention_inputs.cu_seqlens_device);
    printTensorInfo("cu_seqlens_host", inputs.attention_inputs.cu_seqlens);
    printTensorInfo("cu_kv_seqlens_device", inputs.attention_inputs.cu_kv_seqlens_device);
    printTensorInfo("sequence_lengths_plus_1_device", inputs.attention_inputs.sequence_lengths_plus_1_device);
    printTensorInfo("decode_cu_seqlens_device", inputs.attention_inputs.decode_cu_seqlens_device);
    printTensorInfo("padding_offset", inputs.attention_inputs.padding_offset);

    std::cout << "  context_total_kv_length: " << inputs.attention_inputs.context_total_kv_length << std::endl;
    std::cout << "  total_tokens: " << inputs.attention_inputs.total_tokens << std::endl;

    std::cout << "  prefill_cuda_graph_copy_params: ";
    if (inputs.attention_inputs.prefill_cuda_graph_copy_params.has_value()) {
        const auto& p = inputs.attention_inputs.prefill_cuda_graph_copy_params.value();
        std::cout << "set" << std::endl;
        std::cout << "    max_seq_len: " << p.max_seq_len << ", max_batch_size: " << p.max_batch_size << std::endl;
        std::cout << "    cuda_graph_prefill_batch_size: defined=" << p.cuda_graph_prefill_batch_size.defined();
        if (p.cuda_graph_prefill_batch_size.defined()) {
            std::cout << ", shape=[";
            for (int i = 0; i < p.cuda_graph_prefill_batch_size.dim(); i++) {
                std::cout << p.cuda_graph_prefill_batch_size.size(i);
                if (i < p.cuda_graph_prefill_batch_size.dim() - 1)
                    std::cout << ", ";
            }
            std::cout << "]";
            if (p.cuda_graph_prefill_batch_size.numel() > 0) {
                auto cpu_t = p.cuda_graph_prefill_batch_size.cpu();
                int  n     = std::min(static_cast<int>(cpu_t.numel()), 32);
                std::cout << ", values(" << n << ")=[";
                for (int i = 0; i < n; i++) {
                    std::cout << cpu_t.data_ptr<int>()[i];
                    if (i < n - 1)
                        std::cout << ", ";
                }
                if (cpu_t.numel() > 32)
                    std::cout << ", ...";
                std::cout << "]";
            }
        }
        std::cout << std::endl;
    } else {
        std::cout << "nullopt" << std::endl;
    }

    std::cout << "=============================================" << std::endl;
}

}  // namespace rtp_llm
