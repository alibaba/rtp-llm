"""Decode checked MCKINDEX pages into bounded-width, little-endian working tables."""

import hashlib
import mmap
import struct
import zlib

import numpy as np
import zstandard
from mckidx_writer import CHAIN_PAGE, HEADER, IMAGE, REQUEST, REQUEST_PAGE


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unpack(path, directory):
    with path.open("rb") as source, mmap.mmap(
        source.fileno(), 0, access=mmap.ACCESS_READ
    ) as data:
        magic, count, chains, pages, media, images, caps, payload, last, _, digest = (
            HEADER.unpack_from(data)
        )
        n_pages = (count + 1023) // 1024
        require(
            magic == b"MCKINDEX"
            and count > 0
            and pages >= 0
            and images >= 0
            and caps >= 0
            and chains == HEADER.size + n_pages * 20
            and media == chains + pages * 28
            and payload == media + images * 12 + caps * 8
            and payload < len(data),
            "invalid MCKINDEX header",
        )
        require(
            hashlib.sha256(memoryview(data)[HEADER.size :]).digest() == digest,
            "payload digest mismatch",
        )
        decoder = zstandard.ZstdDecompressor()

        def pointer(at, layout):
            raw = data[at : at + layout.size]
            require(
                zlib.crc32(raw) == struct.unpack_from(">I", data, at + layout.size)[0],
                "index CRC mismatch",
            )
            return layout.unpack(raw)

        def page(offset, size, expected):
            require(
                offset >= 0 and size > 0 and payload + offset + size <= len(data),
                "page outside payload",
            )
            raw = decoder.decompress(
                data[payload + offset : payload + offset + size],
                max_output_size=expected,
            )
            require(len(raw) == expected, "invalid page size")
            return raw

        prefix_count = 0
        next_node = 1
        with (directory / "input.chains.bin").open("wb") as out:
            out.write(bytes(8))
            for i in range(pages):
                first, offset, size, rows = pointer(chains + i * 28, CHAIN_PAGE)
                require(0 < rows <= 256, "invalid chain count")
                entries = np.frombuffer(
                    page(offset, size, rows * 20),
                    dtype=[("start", ">i8"), ("parent", ">i8"), ("length", ">i4")],
                )
                starts, parents, lengths = (entries[key] for key in entries.dtype.names)
                require(
                    first == starts[0]
                    and first >= next_node
                    and np.all(lengths > 0)
                    and np.all(parents >= 0)
                    and np.all(parents < starts)
                    and np.all(starts[:-1] + lengths[:-1] <= starts[1:]),
                    "invalid prefix chain",
                )
                np.column_stack((starts, parents, lengths)).astype("<i8").tofile(out)
                next_node = int(starts[-1]) + int(lengths[-1])
                prefix_count += rows
            out.seek(0)
            out.write(struct.pack("<Q", prefix_count))

        previous = 0
        multimodal = 0
        with (directory / "input.rows.bin").open("wb") as out:
            out.write(struct.pack("<QQ", count, last))
            for i in range(n_pages):
                offset, size, raw_size = pointer(HEADER.size + i * 20, REQUEST_PAGE)
                rows = min(1024, count - i * 1024)
                require(
                    rows * 30 <= raw_size <= rows * (30 + 256 * IMAGE.size),
                    "invalid request page size",
                )
                raw = page(offset, size, raw_size)
                starts = np.frombuffer(raw, dtype=">u4", count=rows).astype(np.int64)
                lengths = np.diff(starts, append=raw_size - rows * 4)
                require(
                    starts[0] == 0
                    and np.all(lengths >= REQUEST.size)
                    and np.all((lengths - REQUEST.size) % IMAGE.size == 0),
                    "invalid request offsets",
                )
                at = starts + rows * 4
                words = np.ndarray(
                    (len(raw) - 7,), dtype=">i8", buffer=raw, strides=(1,)
                )
                times, leaves = words[at], words[at + 8]
                require(
                    times[0] >= previous
                    and np.all(times[1:] >= times[:-1])
                    and np.all(leaves >= 0),
                    "invalid request order",
                )
                has_image = lengths > REQUEST.size
                multimodal += int(has_image.sum())
                np.column_stack((times, leaves, np.where(has_image, 0, -1))).astype(
                    "<i8"
                ).tofile(out)
                previous = int(times[-1])
        require(previous == last, "last arrival mismatch")
        return {
            "requests": count,
            "multimodal_requests": multimodal,
            "payload_sha256": digest.hex(),
        }
