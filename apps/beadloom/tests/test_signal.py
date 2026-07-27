import os
import signal
import subprocess
import sys
import time


def test_sigint_closes_desktop_application() -> None:
    environment = os.environ.copy()
    environment["QT_QPA_PLATFORM"] = "offscreen"
    process = subprocess.Popen(
        [sys.executable, "-m", "beadloom"],
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(0.8)
        process.send_signal(signal.SIGINT)
        return_code = process.wait(timeout=3)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()

    assert return_code == 0
