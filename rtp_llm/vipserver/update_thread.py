import logging
import threading
import time


class UpdateThread(threading.Thread):
    def __init__(self, name, func, interval=10):
        threading.Thread.__init__(self)
        self.name = name
        self.func = func
        self.interval = interval
        self.stop_flag = False
        self.setDaemon(True)

    def run(self):
        while not self.stop_flag:
            time.sleep(self.interval)
            try:
                self.func()
            except Exception:
                # A transient refresh failure must not permanently stop the
                # only thread that keeps VipServer host lists fresh.
                logging.exception("update thread %s iteration failed", self.name)
