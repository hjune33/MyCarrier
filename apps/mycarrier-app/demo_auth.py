"""Small shared-demo login. No accounts, user ownership, or public model access."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time
from urllib.parse import urlsplit

from fastapi import HTTPException, Request
from starlette.responses import JSONResponse


class DemoAuth:
    cookie_name = 'mycarrier_demo'

    def __init__(self, password='', *, secret_path=None, clock=time.time):
        self.enabled = bool(password)
        self.clock = clock
        self.password_digest = hashlib.sha256(password.encode()).digest()
        self.attempts = {}
        if self.enabled:
            if len(password) < 12:
                raise ValueError('Demo password must contain at least 12 characters')
            if secret_path is None:
                raise ValueError('Authenticated demo needs persistent local secret storage')
            path = Path(secret_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_symlink():
                raise ValueError('Demo secret must not be a symlink')
            try:
                descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                pass
            else:
                with os.fdopen(descriptor, 'wb') as stream:
                    stream.write(secrets.token_bytes(32))
            self.secret = path.read_bytes()
            if len(self.secret) != 32:
                raise ValueError('Invalid demo signing secret')
            os.chmod(path, 0o600)
            # Stable across ordinary restarts; password rotation revokes cookies.
            self.secret = hmac.new(self.secret, self.password_digest, hashlib.sha256).digest()
            self.session_path = str(path)+'.sessions.sqlite3'
            with sqlite3.connect(self.session_path) as conn:
                conn.execute('CREATE TABLE IF NOT EXISTS demo_logins(client TEXT PRIMARY KEY,expires INTEGER NOT NULL)')
            os.chmod(self.session_path, 0o600)
        else:
            self.secret = secrets.token_bytes(32)

    def _sign(self, value):
        return hmac.new(self.secret, value.encode(), hashlib.sha256).hexdigest()

    def _identity(self, cookies):
        if not self.enabled:
            return 'local'
        token = cookies.get(self.cookie_name, '')
        try:
            client, expires, signature = token.split('.')
            if (len(client) != 48 or not all(c in '0123456789abcdef' for c in client)
                    or not hmac.compare_digest(signature, self._sign(client + '.' + expires))
                    or not self.clock() < int(expires)):
                return None
            with sqlite3.connect(self.session_path) as conn:
                row = conn.execute('SELECT expires FROM demo_logins WHERE client=?', (client,)).fetchone()
            return client if row is not None and row[0] == int(expires) else None
        except (ValueError, TypeError):
            return None

    def _csrf(self, client):
        return self._sign('csrf.' + client)

    @staticmethod
    def origin_matches(connection):
        origin = connection.headers.get('origin')
        if origin is None:
            return True  # Non-browser clients must still send cookie + CSRF.
        try:
            parsed = urlsplit(origin)
            scheme = 'https' if connection.url.scheme in {'https', 'wss'} else 'http'
            return (parsed.scheme == scheme and parsed.netloc.lower() == connection.headers.get('host', '').lower()
                    and not parsed.path and not parsed.query and not parsed.fragment)
        except ValueError:
            return False

    def status(self, connection):
        client = self._identity(connection.cookies)
        return {'authenticated': client is not None, 'auth_required': self.enabled,
                'csrf_token': self._csrf(client) if client is not None else None}

    async def authorize_websocket(self, websocket):
        client = self._identity(websocket.cookies)
        # Browser WebSockets always have an Origin; local synthetic clients may not.
        if client is None or not self.origin_matches(websocket):
            await websocket.close(code=4401 if client is None else 4403)
            return None
        return client

    def install(self, api):
        auth = self

        @api.middleware('http')
        async def protect(request, call_next):
            client = auth._identity(request.cookies)
            request.state.demo_client_id = client
            public = request.url.path in {'/', '/demo/session', '/demo/login'} or request.url.path.startswith('/static/')
            if auth.enabled and not public and client is None:
                return JSONResponse({'detail': '데모 접속 암호로 로그인해주세요.', 'reason': 'login_required'}, 401)
            if auth.enabled and request.method in {'POST', 'DELETE', 'PUT', 'PATCH'}:
                if not auth.origin_matches(request):
                    return JSONResponse({'detail': '허용되지 않은 요청 출처입니다.'}, 403)
                if request.url.path != '/demo/login' and (client is None or not hmac.compare_digest(
                        request.headers.get('x-csrf-token', ''), auth._csrf(client))):
                    return JSONResponse({'detail': '접속 상태를 새로고침해주세요.', 'reason': 'csrf_required'}, 403)
            response = await call_next(request)
            response.headers['Cache-Control'] = 'no-store'
            response.headers['X-Content-Type-Options'] = 'nosniff'
            response.headers['Referrer-Policy'] = 'same-origin'
            response.headers['Permissions-Policy'] = 'camera=(self), microphone=()'
            return response

        @api.get('/demo/session')
        def session(request: Request):
            return auth.status(request)

        @api.post('/demo/login')
        async def login(request: Request):
            if not auth.enabled:
                return auth.status(request)
            # Bound JSON before parsing; never log the supplied secret.
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > 4096:
                    raise HTTPException(413, '입력 크기를 확인해주세요.')
            host = request.client.host if request.client else 'unknown'
            now = auth.clock()
            auth.attempts = {key: value for key, value in auth.attempts.items() if now - value[0] < 60}
            since, count = auth.attempts.get(host, (now, 0))
            if count >= 10:
                raise HTTPException(429, '로그인 시도가 많습니다. 잠시 후 다시 시도해주세요.')
            auth.attempts[host] = (since, count + 1)
            try:
                value = json.loads(body)
                supplied = value.get('password') if isinstance(value, dict) else None
            except (ValueError, UnicodeError):
                supplied = None
            if not isinstance(supplied, str) or not hmac.compare_digest(
                    hashlib.sha256(supplied.encode()).digest(), auth.password_digest):
                raise HTTPException(401, '접속 암호를 확인해주세요.')
            client = secrets.token_hex(24)
            expires = str(int(now) + 8 * 3600)
            with sqlite3.connect(auth.session_path) as conn:
                conn.execute('DELETE FROM demo_logins WHERE expires<=?', (int(now),))
                conn.execute('INSERT INTO demo_logins(client,expires) VALUES(?,?)', (client,int(expires)))
            token = client + '.' + expires + '.' + auth._sign(client + '.' + expires)
            response = JSONResponse({'authenticated': True, 'auth_required': True, 'csrf_token': auth._csrf(client)})
            response.set_cookie(auth.cookie_name, token, max_age=8 * 3600, secure=True,
                                httponly=True, samesite='strict', path='/')
            return response

        @api.post('/demo/logout')
        def logout(request: Request):
            if auth.enabled:
                with sqlite3.connect(auth.session_path) as conn:
                    conn.execute('DELETE FROM demo_logins WHERE client=?', (auth._identity(request.cookies),))
            response = JSONResponse({'authenticated': False, 'auth_required': auth.enabled, 'csrf_token': None})
            response.delete_cookie(auth.cookie_name, path='/', secure=True, httponly=True, samesite='strict')
            return response
