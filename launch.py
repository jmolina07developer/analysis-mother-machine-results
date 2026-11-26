"""
Starts the graphical interface (called by start_windows.bat / start_mac.command).

- checks that the packages are installed (otherwise: run the installer again);
- if the interface is already open, opens it in the browser instead of starting a second copy;
- uses the first free port from 8502 on;
- opens the browser when the interface is ready;
- writes everything to logs/interface_<date>.log (send that file if something goes wrong).
"""
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORTS = range(8502, 8521)
try:
    sys.stdout.reconfigure(errors='replace')
except Exception:
    pass


def say(*lines):
    for line in lines:
        print(' ' + line, flush=True)


def wait_enter():
    try:
        input('\n Press Enter to close this window.')
    except Exception:
        pass


def free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(('127.0.0.1', port)) != 0


def ours(port):
    """an interface of these analyses answers on this port"""
    try:
        with urllib.request.urlopen(f'http://localhost:{port}/_stcore/health', timeout=2) as r:
            ok = r.read().strip() == b'ok'
        mark = HERE / 'logs' / f'.port_{port}'
        return ok and mark.exists()
    except Exception:
        return False


def main():
    say('', 'Mother machine analyses', '-----------------------')
    # 1. packages
    try:
        import streamlit  # noqa: F401
        import numpy, pandas, scipy, sklearn, matplotlib, openpyxl  # noqa: F401,E401
        sys.path.insert(0, str(HERE))
        import mmtools  # noqa: F401
    except Exception as e:  # noqa: BLE001
        say('', f'Something is not installed or is broken: {e}', '',
            'What to do: double-click the installer again (install_windows.bat or install_mac.command),',
            'wait until it finishes and then open the interface again.')
        wait_enter(); return 1
    logs = HERE / 'logs'
    try:
        logs.mkdir(exist_ok=True)
        for old in sorted(logs.glob('interface_*.log'))[:-20]:          # keep the last 20 logs
            old.unlink()
    except Exception:
        logs = Path.home()
    # 2. already open?
    for port in PORTS:
        if not free(port) and ours(port):
            say('', f'The interface is already open (http://localhost:{port}): opening it in the browser.',
                'If the page does not answer, close the other black window of the interface and open this again.')
            webbrowser.open(f'http://localhost:{port}')
            wait_enter(); return 0
    port = next((p for p in PORTS if free(p)), None)
    if port is None:
        say('', 'All the ports 8502-8520 are busy. Restart the computer and try again.'); wait_enter(); return 1
    log = logs / f'interface_{datetime.now():%Y%m%d_%H%M%S}.log'
    env = dict(os.environ, MM_LOG=str(log), PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
    cmd = [sys.executable, '-m', 'streamlit', 'run', str(HERE / 'app.py'), '--server.headless', 'true',
           '--server.address', 'localhost', '--server.port', str(port), '--browser.gatherUsageStats', 'false',
           '--client.toolbarMode', 'viewer', '--server.fileWatcherType', 'none']
    say(f'Starting on http://localhost:{port} …',
        'Keep this window open while you use the interface; close it to stop the interface.',
        f'Log file: {log}', '')
    mark = logs / f'.port_{port}'
    try:
        mark.write_text(str(os.getpid()))
    except Exception:
        pass

    def open_when_ready():
        for _ in range(120):
            try:
                with urllib.request.urlopen(f'http://localhost:{port}/_stcore/health', timeout=2) as r:
                    if r.read().strip() == b'ok':
                        webbrowser.open(f'http://localhost:{port}')
                        say(f'Ready: the interface is open in your browser (http://localhost:{port}).',
                            'If no browser window appeared, open that address yourself.', '')
                        return
            except Exception:
                pass
            time.sleep(1)
        say('', 'The interface has not started after 2 minutes. Look at the messages above;',
            'if there is an error, close this window, run the installer again and try again.')

    threading.Thread(target=open_when_ready, daemon=True).start()
    code = 1
    with open(log, 'a', encoding='utf-8') as f:
        f.write(f'{datetime.now():%Y-%m-%d %H:%M:%S}  launcher: python {sys.version.split()[0]}, port {port}\n')
        try:
            proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding='utf-8', errors='replace', bufsize=1)
            for line in proc.stdout:
                f.write(line); f.flush()
                if 'You can now view' in line or 'URL:' in line or not line.strip():
                    continue                                              # streamlit's own banner: not needed
                print(line, end='', flush=True)
            code = proc.wait()
        except KeyboardInterrupt:
            code = 0
        finally:
            try:
                mark.unlink()
            except Exception:
                pass
    if code not in (0, -2, 130):
        say('', f'The interface stopped with an error (code {code}). The messages above say why;',
            f'the details are in {log}. Run the installer again if the problem is a missing package.')
        wait_enter()
    return code


if __name__ == '__main__':
    sys.exit(main())
