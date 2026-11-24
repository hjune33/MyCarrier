"""Run the password-protected local MPS demo; optionally expose temporary HTTPS.

Secrets remain in mode-0600 local files. This command never trains, downloads
weights, chooses thresholds or records a camera stream. Use .venv-live Python.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def reserve_loopback_port(port):
    reserved = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        reserved.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        reserved.bind(('127.0.0.1', port))
        reserved.listen(128)
        return reserved
    except BaseException:
        reserved.close()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8033)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'service-data/live-demo-2026-11-23')
    parser.add_argument('--flight-api-base', choices=['http://16.178.148.78:8000'], help='Reuse the existing deployed read-only flight API')
    parser.add_argument('--frontend', type=Path, help='Completed Flutter web build to serve with the existing API')
    parser.add_argument('--tunnel', action='store_true', help='Expose authenticated app through cloudflared Quick Tunnel')
    bundled = ROOT/'carrier-runs/live-demo-2026-11-23/bin/cloudflared'
    parser.add_argument('--cloudflared', default=str(bundled) if bundled.is_file() else 'cloudflared')
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error('port must be between 1024 and 65535')
    try:
        reserved = reserve_loopback_port(args.port)
    except OSError:
        parser.error('Selected local port is already in use; no tunnel was started')
    tunnel = None
    try:
        folder = args.data_dir.expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=True)
        password_path = folder/'demo-password.txt'
        if password_path.is_symlink():
            parser.error('Password file must not be a symlink')
        try:
            fd = os.open(password_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, 'w') as stream:
                stream.write(secrets.token_urlsafe(24)+'\n')
        os.chmod(password_path, 0o600)
        password = password_path.read_text().strip()
        if len(password) < 12:
            parser.error('Demo password must contain at least 12 characters')
        os.environ.update({'MYCARRIER_RESEARCH_ROOT': str(ROOT),
            'MYCARRIER_DB_PATH': str(folder/'carriers.db'),
            'MYCARRIER_LIVE_ENABLED': '1', 'MYCARRIER_DEMO_PASSWORD': password})
        if args.flight_api_base is not None:
            os.environ['MYCARRIER_FLIGHT_API_BASE'] = args.flight_api_base
        if args.frontend is not None:
            os.environ['MYCARRIER_FLUTTER_WEB_ROOT'] = str(args.frontend.expanduser().resolve())
        print(f'Local service: http://127.0.0.1:{args.port}', flush=True)
        print(f'Private password file: {password_path} (contents are not logged)', flush=True)
        if args.tunnel:
            binary = shutil.which(args.cloudflared)
            if binary is None:
                parser.error('cloudflared is not installed; supply its local path with --cloudflared')
            tunnel = subprocess.Popen([binary, 'tunnel', '--url', f'http://127.0.0.1:{args.port}',
                                       '--no-autoupdate', '--protocol', 'http2'])
        sys.path.insert(0, str(ROOT/'apps/mycarrier-app'))
        import uvicorn
        from main import app
        # The same reserved socket is served: never publish another process
        # already occupying this port, even if this process later fails startup.
        server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=args.port,
            workers=1, proxy_headers=True, forwarded_allow_ips='127.0.0.1', access_log=False))
        server.run(sockets=[reserved])
    finally:
        reserved.close()
        if tunnel is not None:
            tunnel.terminate()
            try:
                tunnel.wait(timeout=10)
            except subprocess.TimeoutExpired:
                tunnel.kill()
                tunnel.wait()


if __name__ == '__main__':
    main()
