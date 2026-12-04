"""PPU loader preparation; imported only after implementation binding."""


def split_routed_output(t, tp, tp_rank, *, moe_pure_tp_mode=False, **kwargs):
    del kwargs
    if not moe_pure_tp_mode:
        return t
    if tp <= 0 or not 0 <= tp_rank < tp or t.shape[1] % tp:
        raise ValueError("PPU routed intermediate dimension must divide TP")
    w = t.shape[1] // tp
    return t.narrow(1, tp_rank * w, w)


def split_shared_weight(t, tp, tp_rank, *, projection, scale=False, **kwargs):
    """Prepare the TP owner's tensor at both initial load and weight update."""
    del kwargs
    import torch

    if tp <= 0 or not 0 <= tp_rank < tp:
        raise ValueError("PPU shared expert requires a positive TP size and valid rank")
    dtype, blk = (torch.float8_e8m0fnu, 1) if scale else (torch.float8_e4m3fn, 128)
    if t.ndim != 2 or t.dtype != dtype or not t.is_contiguous():
        raise ValueError(f"Shared expert requires a contiguous 2D {dtype} tensor")
    if min(t.shape) <= 0:
        raise ValueError("Shared expert dimensions must be positive")
    if projection == "w13":
        if t.shape[0] % (2 * blk * tp) or t.shape[1] % blk:
            raise ValueError("Shared w13 must preserve block-128 TP scale geometry")
        half = t.shape[0] // 2
        w, s = half // tp, tp_rank * (half // tp)
        u = t.view(torch.uint8)
        out = torch.cat((u[s : s + w], u[half + s : half + s + w]), dim=0).view(t.dtype)
    elif projection == "w2":
        if t.shape[0] % blk or t.shape[1] % (blk * tp):
            raise ValueError("Shared w2 must preserve block-128 TP scale geometry")
        w = t.shape[1] // tp
        out = t[:, tp_rank * w : (tp_rank + 1) * w].contiguous()
    else:
        raise ValueError(f"Unknown shared projection: {projection}")
    return out.to(torch.float32) if scale else out


def tp_split_strategies():
    from functools import partial

    from rtp_llm.utils import model_weight as mw

    w = mw.W
    out = (w.v4_routed_w1_w, w.v4_routed_w1_s, w.v4_routed_w3_w, w.v4_routed_w3_s)
    down = (w.v4_routed_w2_w, w.v4_routed_w2_s)
    sh = (
        (w.v4_shared_w13_w, "w13", False),
        (w.v4_shared_w13_s, "w13", True),
        (w.v4_shared_w2_w, "w2", False),
        (w.v4_shared_w2_s, "w2", True),
    )
    return {
        **dict.fromkeys(out, split_routed_output),
        **dict.fromkeys(down, mw.sp_moe_neg1),
        **{n: partial(split_shared_weight, projection=p, scale=sc) for n, p, sc in sh},
    }


def configure_weight_splits(info):
    """Specialize only this PPU model's descriptors, leaving global tables intact."""
    from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight
    from rtp_llm.models_py.modules.dsv4.ppu.moe.routed_weight import PpuRoutedWeight

    strategies = tp_split_strategies()

    def configure(wt):
        if wt.name in strategies:
            if type(wt) is MoeAtomicWeight:
                params = MoeAtomicWeight.extract_params(PpuRoutedWeight, wt, None)
                return PpuRoutedWeight(**params)
            try:
                table = wt.gpt_style_tp_strategy
            except AttributeError:
                table = None
            if table is not None:
                wt.gpt_style_tp_strategy = {**table, wt.name: strategies[wt.name]}
        try:
            children = wt.sub_weights
        except AttributeError:
            children = None
        if children:
            for name, child in children.items():
                children[name] = configure(child)
        return wt

    for layer in info.layer_weights:
        layer[:] = [configure(w) for w in layer]
    info.weights[:] = [configure(w) for w in info.weights]
