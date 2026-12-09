"""Keep macOS idle system sleep disabled only for a live worker process."""
import subprocess
import sys
import threading

CAFFEINATE = '/usr/bin/caffeinate'


def hold_awake(worker, log):
    """Do not change display sleep or persistent system settings.

    -w binds the OS assertion to the worker even if the server disappears.
    A separate reaper also handles very short-lived workers and reaps our helper.
    """
    if sys.platform != 'darwin' or worker.poll() is not None:
        return None
    try:
        helper = subprocess.Popen(
            [CAFFEINATE, '-i', '-w', str(worker.pid)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            start_new_session=True,
        )
    except OSError as exc:
        print('Orman: caffeinate başlatılamadı:', exc, file=sys.stderr, flush=True)
        return None

    def release():
        try:
            worker.wait()
        finally:
            # -w normally exits on its own. Explicit cleanup also covers a
            # worker that exited before caffeinate registered its PID watcher.
            if helper.poll() is None:
                helper.terminate()
            try:
                helper.wait(timeout=3)
            except subprocess.TimeoutExpired:
                helper.kill()
                helper.wait()

    threading.Thread(target=release, name='orman-awake-'+str(worker.pid), daemon=True).start()
    return helper
