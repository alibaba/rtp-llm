package org.flexlb.constraint;

import lombok.extern.slf4j.Slf4j;
import org.springframework.core.io.AbstractResource;
import org.springframework.core.io.Resource;

import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.lang.ref.Cleaner;
import java.nio.file.Files;
import java.nio.file.Path;

/** Pin a retired CSR until an accepted download finishes, fails, or is cancelled. */
@Slf4j
final class ConstraintTreeArtifactFile {
    private static final Cleaner CLEANER = Cleaner.create();
    private final Path file;
    private int readers;
    private boolean retired;

    ConstraintTreeArtifactFile(Path file) { this.file = file; }

    synchronized Resource acquire(long size) {
        if (retired) { throw new IllegalStateException("CSR artifact is retired"); }
        readers++;
        return new DownloadResource(this, size);
    }

    synchronized void retire() { retired = true; deleteIfUnused(); }
    private synchronized void release() { readers--; deleteIfUnused(); }

    private void deleteIfUnused() {
        if (retired && readers == 0) {
            try { Files.deleteIfExists(file); }
            catch (IOException e) { log.warn("could not remove retired CSR file {}", file, e); }
        }
    }

    private static final class DownloadResource extends AbstractResource {
        private final ConstraintTreeArtifactFile owner;
        private final long size;
        private final Cleaner.Cleanable cleanable;

        DownloadResource(ConstraintTreeArtifactFile owner, long size) {
            this.owner = owner;
            this.size = size;
            // Also release a response discarded before the body is subscribed.
            // The action captures only owner, never this resource.
            this.cleanable = CLEANER.register(this, owner::release);
        }

        @Override public String getDescription() { return "leased constraint CSR"; }
        @Override public long contentLength() { return size; }
        @Override public InputStream getInputStream() throws IOException {
            try {
                return new FilterInputStream(Files.newInputStream(owner.file)) {
                    @Override public void close() throws IOException {
                        try { super.close(); } finally { DownloadResource.this.cleanable.clean(); }
                    }
                };
            } catch (IOException error) { cleanable.clean(); throw error; }
        }
    }
}
