#pragma once

#include <string>

#include "rtp_llm/cpp/config/RoleTypes.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

enum class MMProcessorKind { NONE, LOCAL, REMOTE, INVALID };

inline const char* mmProcessorKindName(MMProcessorKind kind) {
    switch (kind) {
        case MMProcessorKind::NONE:
            return "NONE";
        case MMProcessorKind::LOCAL:
            return "LOCAL";
        case MMProcessorKind::REMOTE:
            return "REMOTE";
        case MMProcessorKind::INVALID:
            return "INVALID";
    }
    return "UNKNOWN";
}

inline const char* vitSeparationName(VitSeparation separation) {
    switch (separation) {
        case VitSeparation::VIT_SEPARATION_LOCAL:
            return "LOCAL";
        case VitSeparation::VIT_SEPARATION_ROLE:
            return "ROLE";
        case VitSeparation::VIT_SEPARATION_REMOTE:
            return "REMOTE";
    }
    return "UNKNOWN";
}

inline bool usesPrefillOwnedLocalVit(const std::string& model_type, VitSeparation separation) {
    return model_type == "qwen4_exp" && separation == VitSeparation::VIT_SEPARATION_LOCAL;
}

/** Later PP stages receive activations and do not create a local multimodal engine.
 *  Keep ingress ownership aligned with LanguageCppEngine in rpc_engine.py so those stages can initialize. */
inline bool ownsMultimodalIngress(
    RoleType role_type, int64_t tp_rank, int64_t pp_rank, VitSeparation vit_separation, const std::string& model_type) {
    return pp_rank == 0 && tp_rank == 0
           && (role_type == RoleType::PDFUSION || role_type == RoleType::PREFILL
               || (role_type == RoleType::DECODE && vit_separation == VitSeparation::VIT_SEPARATION_LOCAL
                   && !usesPrefillOwnedLocalVit(model_type, vit_separation)));
}

inline MMProcessorKind resolveMMProcessorKind(bool               is_multimodal,
                                              VitSeparation      vit_separation,
                                              bool               has_local_engine,
                                              RoleType           role_type,
                                              int64_t            tp_rank,
                                              int64_t            pp_rank,
                                              const std::string& model_type = {}) {
    const bool owns_ingress =
        is_multimodal && ownsMultimodalIngress(role_type, tp_rank, pp_rank, vit_separation, model_type);
    if (has_local_engine && !owns_ingress) {
        return MMProcessorKind::INVALID;
    }
    if (!owns_ingress) {
        return MMProcessorKind::NONE;
    }
    if (vit_separation == VitSeparation::VIT_SEPARATION_LOCAL) {
        return has_local_engine ? MMProcessorKind::LOCAL : MMProcessorKind::INVALID;
    }
    if (vit_separation == VitSeparation::VIT_SEPARATION_REMOTE) {
        return has_local_engine ? MMProcessorKind::INVALID : MMProcessorKind::REMOTE;
    }
    return MMProcessorKind::INVALID;
}

inline std::string mmProcessorConfigError(VitSeparation      vit_separation,
                                          bool               has_local_engine,
                                          RoleType           role_type,
                                          int64_t            tp_rank,
                                          int64_t            pp_rank,
                                          const std::string& model_type) {
    return "invalid multimodal processor config: vit_separation=" + std::string(vitSeparationName(vit_separation))
           + ", has_local_engine=" + (has_local_engine ? "true" : "false")
           + ", role_type=" + roleTypeToString(role_type) + ", tp_rank=" + std::to_string(tp_rank)
           + ", pp_rank=" + std::to_string(pp_rank) + ", model_type=" + model_type
           + " (LanguageCppEngine mm_process_engine ownership does not match this process/configuration"
             " -- see rtp_llm/async_decoder_engine/rpc_engine.py)";
}

struct MMProcessorDecision {
    MMProcessorKind kind  = MMProcessorKind::NONE;
    std::string     error;

    bool ok() const {
        return error.empty();
    }
};

inline MMProcessorDecision resolveAndLogMMProcessorKind(bool               is_multimodal,
                                                        VitSeparation      vit_separation,
                                                        bool               has_local_engine,
                                                        RoleType           role_type,
                                                        int64_t            tp_rank,
                                                        int64_t            pp_rank,
                                                        const std::string& model_type,
                                                        const std::string& entry) {
    MMProcessorDecision decision;
    decision.kind = resolveMMProcessorKind(
        is_multimodal, vit_separation, has_local_engine, role_type, tp_rank, pp_rank, model_type);

    const std::string described = "entry=" + entry + ", vit_separation=" + vitSeparationName(vit_separation)
                                  + ", role_type=" + roleTypeToString(role_type)
                                  + ", tp_rank=" + std::to_string(tp_rank) + ", pp_rank=" + std::to_string(pp_rank)
                                  + ", model_type=" + model_type;
    RTP_LLM_LOG_INFO("multimodal processor decision: %s, has_local_engine=%s, kind=%s",
                     described.c_str(),
                     has_local_engine ? "true" : "false",
                     mmProcessorKindName(decision.kind));
    if (decision.kind == MMProcessorKind::INVALID) {
        decision.error =
            mmProcessorConfigError(vit_separation, has_local_engine, role_type, tp_rank, pp_rank, model_type);
    }
    return decision;
}

}  // namespace rtp_llm
