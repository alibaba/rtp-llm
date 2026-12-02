package org.flexlb.constraint;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.util.zip.CRC32;

/** Bounded upload envelope; the assembled file remains the unchanged CSR v2 format. */
final class ConstraintTreeChunks {
    static final int HEADER = 176;
    static final int MAX_CHUNK = 16 * 1024 * 1024;

    static byte[] read(FileChannel file, ConstraintTreeModels.SerializedArtifact artifact, long offset, int chunkBytes)
            throws IOException {
        long total = artifact.metadata().serializedSizeBytes();
        if (file.size() != total || offset < 0 || offset >= total || chunkBytes < 1 || chunkBytes > MAX_CHUNK) {
            throw new IOException("invalid CSR upload file, offset or chunk size");
        }
        int count = (int) Math.min(chunkBytes, total - offset);
        byte[] block = new byte[HEADER + count];
        ByteBuffer payload = ByteBuffer.wrap(block, HEADER, count);
        long position = offset;
        while (payload.hasRemaining()) {
            int n = file.read(payload, position);
            if (n < 0) { throw new IOException("truncated CSR file"); }
            position += n;
        }
        CRC32 crc = new CRC32();
        crc.update(block, HEADER, count);
        ByteBuffer header = ByteBuffer.wrap(block).order(ByteOrder.LITTLE_ENDIAN);
        header.put("RTPCSC01".getBytes(StandardCharsets.US_ASCII)).putInt(1).putInt(HEADER)
                .putLong(artifact.version()).putLong(total).putLong(offset).putInt(count).putInt((int) crc.getValue())
                .put(artifact.mappingFingerprint().getBytes(StandardCharsets.US_ASCII))
                .put(artifact.contentSha256().getBytes(StandardCharsets.US_ASCII));
        return block;
    }
}
