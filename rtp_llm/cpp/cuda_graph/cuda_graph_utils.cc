#include "rtp_llm/cpp/cuda_graph/cuda_graph_utils.h"
#include <iostream>
#include <utility>

namespace rtp_llm {

bool attnBackendRequiresHostMirrors(const py::object& attn_pyobj) {
    py::gil_scoped_acquire gil;
    if (!attn_pyobj || attn_pyobj.is_none()) {
        return true;
    }
    auto backend_requires_mirrors = [](const py::handle& h) {
        if (!h || h.is_none()) {
            return true;
        }
        // Check skip_host_block_table_mirror_d2h BEFORE requires_host_mirrors because
        // SparseGqaFmhaImpl inherits FMHAImplBase.requires_host_mirrors == True.
        if (py::hasattr(h, "skip_host_block_table_mirror_d2h")
            && h.attr("skip_host_block_table_mirror_d2h").cast<bool>()) {
            return false;
        }
        return !py::hasattr(h, "requires_host_mirrors") || h.attr("requires_host_mirrors").cast<bool>();
    };
    if (py::isinstance<py::dict>(attn_pyobj)) {
        auto impls = attn_pyobj.cast<py::dict>();
        if (impls.empty()) {
            return true;
        }
        for (auto item : impls) {
            if (backend_requires_mirrors(item.second)) {
                return true;
            }
        }
        return false;
    }
    return backend_requires_mirrors(attn_pyobj);
}

void refreshTaggedAttentionInputs(torch_ext::PyModelInputs& inputs) {
    for (auto& [tag, tagged_inputs] : inputs.attention_inputs_by_tag) {
        (void)tag;
        auto kernel_block_id                          = tagged_inputs.kv_cache_kernel_block_id;
        auto kernel_block_id_device                   = tagged_inputs.kv_cache_kernel_block_id_device;
        auto block_id                                 = tagged_inputs.kv_cache_block_id;
        auto block_id_device                          = tagged_inputs.kv_cache_block_id_device;
        tagged_inputs                                 = inputs.attention_inputs;
        tagged_inputs.kv_cache_kernel_block_id        = std::move(kernel_block_id);
        tagged_inputs.kv_cache_kernel_block_id_device = std::move(kernel_block_id_device);
        tagged_inputs.kv_cache_block_id               = std::move(block_id);
        tagged_inputs.kv_cache_block_id_device        = std::move(block_id_device);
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
