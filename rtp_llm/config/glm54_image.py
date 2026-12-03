"""Per-image resolution policy for GLM-5.4 requests."""


def image_detail_max_pixels(detail: str | None) -> int:
    if detail == "low":
        return 512 * 512
    if detail in (None, "auto", "high", "original"):
        return -1
    raise ValueError("image detail must be low, high, original, or auto")
