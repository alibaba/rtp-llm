"""Attach GDB to this test's own rank-zero worker and retain its transcript."""

import shutil
import signal
import subprocess
import threading
from pathlib import Path


class DeviceTreeCapture:
    def __init__(self, out, role_pid, rank_pid):
        self.out = out
        self.process = None
        self.reader = None
        self.error = None
        ready = threading.Event()
        gdb = shutil.which("gdb")
        if not gdb:
            self.error = "gdb executable is missing"
            return
        pid = rank_pid
        while pid > 1 and pid != role_pid:
            stat = Path(f"/proc/{pid}/stat").read_text()
            pid = int(stat.rsplit(")", 1)[1].split()[1])
        if pid != role_pid:
            self.error = (
                f"prefill rank {rank_pid} does not belong to service {role_pid}"
            )
            return
        argv = [
            gdb,
            "-nx",
            "-q",
            "-batch",
            "-p",
            str(rank_pid),
            "-ex",
            "set pagination off",
            "-x",
            str(Path(__file__).with_name("registration_tree_gdb.py")),
        ]
        self.process = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )

        def collect():
            with (out / "native-debugger.log").open("w") as log:
                log.write(repr(argv) + "\n")
                for line in self.process.stdout:
                    log.write(line)
                    log.flush()
                    if line.strip() == "REGISTRATION_SNAPSHOT_ARMED":
                        ready.set()
            if not ready.is_set():
                self.error = "GDB failed to attach or resolve the compiled tree method; see native-debugger.log"
                ready.set()

        self.reader = threading.Thread(target=collect, daemon=True)
        self.reader.start()
        if not ready.wait(timeout=180):
            self.error = "GDB did not arm its breakpoint within 180 seconds"
            self.close()

    def select(self, label):
        path = self.out / "capture-tree"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(label)
        temporary.replace(path)

    def close(self):
        if self.process and self.process.poll() is None:
            # Interrupt only this test's debugger; its CLI detaches from this test's worker.
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        if self.reader:
            self.reader.join(timeout=10)
