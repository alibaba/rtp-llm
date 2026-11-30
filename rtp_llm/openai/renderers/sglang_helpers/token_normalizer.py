"""
Token-level input normalization for MTP (Multi-Token-Per-step) streaming.

This module implements token-level decomposition to make detectors MTP-safe by ensuring
they receive text decoded from individual tokens rather than multi-token chunks.

Design Note:
    This normalizer is designed to be stateless and created fresh each iteration.
    The caller (reasoning_tool_base_renderer.py) handles state by:
    1. Tracking last_output_ids and last_token_length
    2. Computing prev_token_ids = last_output_ids[-last_token_length:]
    3. This gives the normalizer the context it needs to resolve incomplete UTF-8

Theoretical Foundation:
    Extended Transition Function Decomposition (from Compiler Theory):
    δ*(q₀, w) = δ(δ*(...δ(q₀, t₁), t₂), ...), tₙ)
    where w = t₁t₂...tₙ (string decomposition into tokens)

Key Insight:
    Multi-token input can be decomposed into sequential single-token processing.
    This moves complexity from FSM logic (detector code) to data pipeline (token iteration).

Usage:
    # Created fresh each iteration (stateless)
    normalizer = TokenNormalizer(tokenizer)
    for delta_text in normalizer.normalize_tokens(prev_tokens, new_tokens):
        result = detector.parse_streaming_increment(delta_text, tools)
        # process result...
"""

import logging
from typing import Generator, List

logger = logging.getLogger(__name__)

# Max number of tokens to include in the sliding window when resolving incomplete
# UTF-8 sequences.  UTF-8 uses at most 4 bytes per code-point; with byte-level BPE
# each byte can be its own token, so a single character may span up to 4 tokens.
# Qwen-style tokenizers sometimes merge a preceding space into the same token as the
# first byte (e.g. " 薯" → 3 tokens), giving 5 tokens for space + 4-byte char.
# 6 provides a small safety margin.
_MAX_UTF8_WINDOW = 6


def expand_prev_window(tokenizer, output_ids: List[int], last_token_length: int) -> int:
    """Widen the bounded prev-token window while its decode contains U+FFFD.

    A replacement character can be caused by missing context on the left or
    by an incomplete code point on the right. Retaining more bounded context
    gives the next normalization pass a stable decoded prefix;
    _calculate_yielded_length() separately treats only a trailing replacement
    character as pending output.

    Returns the (possibly increased) last_token_length.
    """
    if last_token_length <= 0 or not output_ids:
        return last_token_length
    max_expand = min(len(output_ids), last_token_length + _MAX_UTF8_WINDOW)
    while last_token_length < max_expand:
        window = output_ids[-last_token_length:]
        if "\uFFFD" not in tokenizer.decode(window):
            break
        last_token_length += 1
    return last_token_length


class TokenNormalizer:
    """
    Normalizes multi-token input into single-token text deltas for detectors.

    This is a stateless normalizer - it does not maintain state across calls.
    The caller is responsible for tracking context via prev_token_ids.

    Handles edge cases like incomplete UTF-8 sequences (\\uFFFD) by using
    a sliding window to combine tokens when necessary.
    """

    def __init__(self, tokenizer):
        """
        Initialize the token normalizer.

        Args:
            tokenizer: Tokenizer instance with decode() method
        """
        self.tokenizer = tokenizer

    def normalize_tokens(
        self, prev_token_ids: List[int], new_token_ids: List[int]
    ) -> Generator[str, None, None]:
        """
        Decompose multi-token input into single-token text deltas.

        Uses an adaptive sliding window to handle multi-byte UTF-8 characters split
        across tokens (common in ChatGLM and Qwen tokenizers).

        Args:
            prev_token_ids: Previously decoded token IDs (for context)
            new_token_ids: New token IDs from current iteration (may be 1+ tokens with MTP)

        Yields:
            str: Text delta for each token (decoded incrementally)
        """
        if not new_token_ids:
            return

        yielded_length = self._calculate_yielded_length(prev_token_ids)

        for i in range(len(new_token_ids)):
            cumulative_tokens = prev_token_ids + new_token_ids[: i + 1]
            decoded_cumulative = self.tokenizer.decode(cumulative_tokens)
            delta_text = decoded_cumulative[yielded_length:]

            if delta_text and "\uFFFD" in delta_text:
                # Try to resolve with a sliding window that includes future tokens
                valid_delta = self._try_resolve_with_future_tokens(
                    prev_token_ids, new_token_ids, i, yielded_length
                )
                if valid_delta and valid_delta != "\uFFFD":
                    yield valid_delta
                    yielded_length += len(valid_delta)
                # If can't resolve, skip this token - caller's prev_token_ids will
                # include it next iteration, allowing resolution then
                continue

            if delta_text:
                yield delta_text
                yielded_length += len(delta_text)

    def normalize_tokens_joined(
        self, prev_token_ids: List[int], new_token_ids: List[int]
    ) -> str:
        """
        Return ``"".join(self.normalize_tokens(prev_token_ids, new_token_ids))`` in linear time.

        For non-streaming callers that receive all generated tokens at once, calling
        ``normalize_tokens`` decodes every prefix ``1..N`` cleanly in streaming chunks but
        incurs O(N^2) work on a single merged sequence.
        """
        if not new_token_ids:
            return ""

        prev_decoded = self.tokenizer.decode(prev_token_ids) if prev_token_ids else ""
        if not prev_decoded.endswith("\uFFFD"):
            decoded_all = self.tokenizer.decode(prev_token_ids + new_token_ids)
            delta_all = decoded_all[len(prev_decoded) :]
            if "\uFFFD" not in delta_all:
                return delta_all

            if len(new_token_ids) > _MAX_UTF8_WINDOW:
                split = len(new_token_ids) - _MAX_UTF8_WINDOW
                prefix_all = prev_token_ids + new_token_ids[:split]
                prefix_decoded = self.tokenizer.decode(prefix_all)
                prefix_delta = prefix_decoded[len(prev_decoded) :]
                if "\uFFFD" not in prefix_delta:
                    tail_prev_len = expand_prev_window(
                        self.tokenizer,
                        prefix_all,
                        min(len(prefix_all), _MAX_UTF8_WINDOW),
                    )
                    tail_prev = prefix_all[-tail_prev_len:] if tail_prev_len > 0 else []
                    return prefix_delta + "".join(
                        self.normalize_tokens(tail_prev, new_token_ids[split:])
                    )

        chunk_size = 64
        if len(new_token_ids) <= chunk_size:
            return "".join(self.normalize_tokens(prev_token_ids, new_token_ids))

        parts: List[str] = []
        idx = 0
        n = len(new_token_ids)
        cur_prev = list(prev_token_ids)
        while idx < n:
            end = min(idx + chunk_size, n)
            if end < n:
                # Keep split multi-byte UTF-8 sequences inside the same chunk when possible.
                for lookahead in range(_MAX_UTF8_WINDOW + 1):
                    if end + lookahead > n:
                        break
                    cand_dec = self.tokenizer.decode(
                        cur_prev + new_token_ids[idx : end + lookahead]
                    )
                    if not cand_dec.endswith("\uFFFD"):
                        end = end + lookahead
                        break
            chunk = new_token_ids[idx:end]
            cur_prev_dec = self.tokenizer.decode(cur_prev) if cur_prev else ""
            emitted_chunk = None
            if not cur_prev_dec.endswith("\uFFFD"):
                chunk_all_dec = self.tokenizer.decode(cur_prev + chunk)
                chunk_delta = chunk_all_dec[len(cur_prev_dec) :]
                if "\uFFFD" not in chunk_delta:
                    emitted_chunk = chunk_delta
            if emitted_chunk is None:
                emitted_chunk = "".join(self.normalize_tokens(cur_prev, chunk))
            if emitted_chunk:
                parts.append(emitted_chunk)
            idx = end
            all_seen = prev_token_ids + new_token_ids[:idx]
            win_len = expand_prev_window(
                self.tokenizer, all_seen, min(len(all_seen), _MAX_UTF8_WINDOW)
            )
            cur_prev = all_seen[-win_len:] if win_len > 0 else []
        return "".join(parts)

    def _calculate_yielded_length(self, prev_token_ids: List[int]) -> int:
        """
        Calculate the decoded offset of text handled in the previous pass.

        Key insight: If prev_decoded ends with \uFFFD, it means the last token(s)
        produced incomplete output that was NOT yielded. In that case, we need to
        find where the incomplete portion starts and only count the complete part.

        We do this by iteratively decoding shorter prefixes of prev_token_ids
        until we find one that no longer ends with a replacement character.

        IMPORTANT: We must check token boundaries, not just strip \uFFFD from the
        end, because the character(s) before \uFFFD may also be part of the
        incomplete sequence (e.g., a space that's part of a multi-token encoding).

        The caller supplies an ordered suffix of the token stream. If that suffix
        starts on a UTF-8 continuation byte, its decode can begin with \uFFFD.
        That placeholder was not emitted, but it still occupies one position in
        subsequent cumulative decodes and must be included in the slicing offset.
        Tokenizer APIs cannot distinguish decoding failure from a literal trailing
        U+FFFD, so a trailing replacement character is conservatively treated as
        pending incomplete output.

        Args:
            prev_token_ids: Previously decoded token IDs

        Returns:
            int: Decoded offset of text handled in the previous pass
        """
        if not prev_token_ids:
            return 0

        prev_decoded = self.tokenizer.decode(prev_token_ids)

        # Only a replacement character at the end represents an incomplete
        # trailing UTF-8 sequence that has not been yielded yet. A replacement
        # character earlier in the string can come from a context window that
        # starts on a UTF-8 continuation token; its position and the complete
        # text after it belong to the already-handled decoded prefix.
        if not prev_decoded.endswith("\uFFFD"):
            return len(prev_decoded)

        # There's an incomplete trailing sequence. Iterate backwards to find the
        # longest prefix whose trailing UTF-8 sequence is complete.
        for split_point in range(len(prev_token_ids) - 1, -1, -1):
            prefix_tokens = prev_token_ids[:split_point]
            if not prefix_tokens:
                return 0
            prefix_decoded = self.tokenizer.decode(prefix_tokens)
            if not prefix_decoded.endswith("\uFFFD"):
                return len(prefix_decoded)

        # Every prefix ends with incomplete output.
        return 0

    def _try_resolve_with_future_tokens(
        self,
        prev_token_ids: List[int],
        new_token_ids: List[int],
        current_index: int,
        yielded_length: int,
    ) -> str:
        """
        Try to resolve incomplete UTF-8 by looking ahead in the token sequence.

        This method looks at multiple tokens together to find valid UTF-8.
        It's designed for MTP (Multi-Token-Per-step) where multiple tokens arrive together.

        Args:
            prev_token_ids: Previously decoded token IDs (for context)
            new_token_ids: New token IDs including the current and future tokens
            current_index: Index of the current token within new_token_ids
            yielded_length: Length of already-yielded text

        Returns:
            str: Valid UTF-8 text if resolved, empty string otherwise
        """
        max_window_size = _MAX_UTF8_WINDOW

        # Combine prev and new tokens for sliding window context
        combined_tokens = prev_token_ids + new_token_ids
        current_absolute_index = len(prev_token_ids) + current_index

        # How many future tokens we can see (for MTP)
        max_lookahead = len(new_token_ids) - current_index - 1

        # First, check if new tokens alone decode cleanly (no prev context needed)
        # This handles cases where prev has incomplete UTF-8 but new tokens are complete
        # Example: prev=[107] -> '\uFFFD', new=[34718] -> '片' (complete alone)
        for lookahead in range(max_lookahead + 1):
            new_only_tokens = new_token_ids[
                current_index : current_index + 1 + lookahead
            ]
            if new_only_tokens:
                new_only_decoded = self.tokenizer.decode(new_only_tokens)
                if "\uFFFD" not in new_only_decoded:
                    # New tokens alone are valid! Return them directly
                    return new_only_decoded

        # Try different combinations of window size and lookahead with prev context
        for lookahead in range(max_lookahead + 1):
            window_end = current_absolute_index + 1 + lookahead

            for window_size in range(2, max_window_size + 1):
                window_start = max(0, window_end - window_size)

                if window_end > len(combined_tokens):
                    continue

                window_tokens = combined_tokens[window_start:window_end]
                window_decoded = self.tokenizer.decode(window_tokens)

                if "\uFFFD" not in window_decoded:
                    # Found valid UTF-8! Calculate what to emit
                    # Get the part that's from the current position onwards
                    full_decoded = self.tokenizer.decode(combined_tokens[:window_end])
                    new_text = full_decoded[yielded_length:]

                    if new_text and "\uFFFD" not in new_text:
                        return new_text

        return ""
