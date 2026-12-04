
#include "rtp_llm/models_py/bindings/common/kernels/embedding_kernels.h"
#include "rtp_llm/models_py/bindings/common/Torch_ext.h"
#include "rtp_llm/models_py/bindings/common/RtpEmbeddingLookup.h"
#include <cstdint>
#include <iostream>
#include <type_traits>
#include <vector>
using namespace std;
namespace th = torch;
using namespace rtp_llm;
namespace rtp_llm {

void embedding(at::Tensor&               output,
               at::Tensor&               input,
               at::Tensor&               weight,
               std::optional<at::Tensor> position_ids,
               std::optional<at::Tensor> token_type_ids,
               std::optional<at::Tensor> text_tokens_mask) {
    CHECK_INPUT(input);
    CHECK_INPUT(weight);
    auto device = input.device();
    CHECK_EQ(weight.device(), device);
    CHECK_DIM(1, input);   // input: (tokens)
    CHECK_DIM(2, weight);  // weight: (hidden_size, hidden_size)
    const int tokens      = input.size(0);
    const int hidden_size = weight.size(1);
    CHECK_EQ(output.size(0), tokens);
    CHECK_EQ(output.size(1), hidden_size);

    StreamType stream              = GET_CURRENT_STREAM();
    auto       tensor_data_or_null = [](const std::optional<at::Tensor>& t) -> const int* {
        return (t.has_value() && t.value().defined() && t.value().numel() > 0) ? t.value().data_ptr<int>() : nullptr;
    };
    // MM hardening: image positions of multimodal-expanded input_ids carry
    // feature hashes, not token ids; consumers must pass text_tokens_mask. A
    // mask shorter than the token rows would silently read OOB in the kernel.
    if (text_tokens_mask.has_value() && text_tokens_mask->defined() && text_tokens_mask->numel() > 0) {
        CHECK_INPUT(text_tokens_mask.value());
        CHECK_EQ(text_tokens_mask->device(), device);
        CHECK_DIM(1, text_tokens_mask.value());
        CHECK_EQ(text_tokens_mask->numel(), input.size(0));  // mask must cover every token row
    }
    if (tokens == 0) {
        return;
    }
    auto* pos_ptr  = tensor_data_or_null(position_ids);
    auto* type_ptr = tensor_data_or_null(token_type_ids);
    auto* mask_ptr = tensor_data_or_null(text_tokens_mask);

    DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FP16(weight.scalar_type(), c_type, [&] {
        const int vecSize = sizeof(float4) / sizeof(c_type);
        if (hidden_size % vecSize == 0 && !pos_ptr && !type_ptr && !mask_ptr) {  // this kernel does not support mask
            invokeEmbeddingLookupVec(static_cast<c_type*>(output.data_ptr()),
                                     static_cast<const c_type*>(weight.data_ptr()),
                                     1.0,
                                     static_cast<const c_type*>(nullptr),  // postition_table
                                     static_cast<const c_type*>(nullptr),  // token_type_table
                                     static_cast<const int*>(input.data_ptr()),
                                     static_cast<const int*>(nullptr),  // position_ids
                                     static_cast<const int*>(nullptr),  // token_types
                                     static_cast<const int*>(nullptr),  // mask
                                     tokens,
                                     hidden_size,
                                     stream);
        } else {
            invokeEmbeddingLookup(static_cast<c_type*>(output.data_ptr()),
                                  static_cast<const c_type*>(weight.data_ptr()),
                                  1.0,
                                  static_cast<const c_type*>(nullptr),  // postition_table
                                  static_cast<const c_type*>(nullptr),  // token_type_table
                                  static_cast<const int*>(input.data_ptr()),
                                  static_cast<const int*>(pos_ptr),   // position_ids
                                  static_cast<const int*>(type_ptr),  // token_types
                                  static_cast<const int*>(mask_ptr),  // mask
                                  tokens,
                                  hidden_size,
                                  stream);
        }
        return true;
    });
}

void embeddingBert(at::Tensor& output,
                   at::Tensor& input,
                   at::Tensor& weight,
                   at::Tensor  combo_position_ids,
                   at::Tensor  position_encoding,
                   at::Tensor  combo_tokens_type_ids,
                   at::Tensor  token_type_embedding,
                   float       input_embedding_scalar) {
    CHECK_INPUT(input);
    CHECK_INPUT(weight);
    CHECK_INPUT(combo_position_ids);
    CHECK_INPUT(position_encoding);
    CHECK_INPUT(combo_tokens_type_ids);
    CHECK_INPUT(token_type_embedding);
    auto device = input.device();
    CHECK_EQ(weight.device(), device);
    CHECK_DIM(1, input);                  // input: (tokens)
    CHECK_DIM(2, weight);                 // weight: (hidden_size, hidden_size)
    CHECK_DIM(1, combo_position_ids);     // combo_position_ids: (tokens)
    CHECK_DIM(2, position_encoding);      // position_encoding: (max_position_embeddings, hidden_size), the
                                          // longest context bert can support is max_position_embeddings
    CHECK_DIM(1, combo_tokens_type_ids);  // combo_tokens_type_ids: (tokens)
    CHECK_DIM(2, token_type_embedding);   // token_type_embedding: (token_type_vocab_size, hidden_size)
    const int tokens      = input.size(0);
    const int hidden_size = weight.size(1);
    CHECK_EQ(output.size(0), tokens);
    CHECK_EQ(output.size(1), hidden_size);
    // Position/type tables must be as wide as the (possibly replicated) token table.
    CHECK_EQ(position_encoding.size(1), hidden_size);
    CHECK_EQ(token_type_embedding.size(1), hidden_size);
    if (tokens == 0) {
        return;
    }
    StreamType stream = GET_CURRENT_STREAM();

    DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FP16(weight.scalar_type(), c_type, [&] {
        invokeEmbeddingLookup(static_cast<c_type*>(output.data_ptr()),
                              static_cast<const c_type*>(weight.data_ptr()),
                              input_embedding_scalar,
                              static_cast<const c_type*>(position_encoding.data_ptr()),     // postition_table
                              static_cast<const c_type*>(token_type_embedding.data_ptr()),  // token_type_table
                              static_cast<const int*>(input.data_ptr()),
                              static_cast<const int*>(combo_position_ids.data_ptr()),     // position_ids
                              static_cast<const int*>(combo_tokens_type_ids.data_ptr()),  // token_types
                              static_cast<const int*>(nullptr),                           // mask
                              tokens,
                              hidden_size,
                              stream);
        return true;
    });
}

}  // namespace rtp_llm
