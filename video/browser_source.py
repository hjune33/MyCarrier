"""브라우저 카메라 입력 (--source browser): 아무 폰이나 링크를 열면 수취대 카메라가 된다.

  [폰 브라우저] 카메라 화면을 JPEG 로 계속 POST /frame
        ▼
  [이 PC] BrowserCamera — cv2.VideoCapture 와 같은 모양(read/get/isOpened/release)이라
          track_search 의 LatestFrameReader·YOLO·판정 흐름을 그대로 쓴다.

폰 브라우저는 https 에서만 카메라를 허용한다 → --tunnel 을 주면 cloudflared 무료 터널로
https://xxxx.trycloudflare.com 링크를 만든다 (가입·도메인 불필요, 링크는 실행할 때마다 바뀜).
링크에는 실행마다 새로 만든 키(k=...)가 붙고, 키가 없는 요청의 사진은 받지 않는다.
"""
import json
import re
import secrets
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

MAX_FRAME_BYTES = 5 * 1024 * 1024

PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>내캐리어 수취대 카메라</title>
<style>
 html,body{margin:0;height:100%;background:#000;color:#fff;font-family:-apple-system,"Apple SD Gothic Neo",sans-serif}
 video{position:fixed;inset:0;width:100%;height:100%;object-fit:contain;background:#000}
 #bar{position:fixed;left:0;right:0;top:0;padding:10px 14px;padding-top:max(10px,env(safe-area-inset-top));
      background:rgba(0,0,0,.55);font-size:14px;display:flex;justify-content:space-between;gap:8px}
 #alert{position:fixed;left:12px;right:12px;bottom:max(20px,env(safe-area-inset-bottom));padding:16px;border-radius:14px;
        background:#16A34A;font-size:18px;font-weight:700;text-align:center;display:none}
 #start{position:fixed;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;
        background:#1E2A44;gap:14px;text-align:center;padding:24px}
 #start button{font-size:20px;font-weight:700;padding:16px 28px;border:0;border-radius:14px;background:#2563EB;color:#fff}
 #start p{color:#9FB0CE;font-size:14px;line-height:1.5;margin:0}
 #err{color:#fca5a5}
 #warn{position:fixed;left:12px;right:12px;top:calc(max(10px,env(safe-area-inset-top)) + 44px);padding:10px 12px;
       border-radius:10px;background:#DC2626;font-size:14px;font-weight:600;display:none}
 #again{position:fixed;left:50%;top:50%;transform:translate(-50%,-50%);font-size:20px;font-weight:700;
        padding:16px 28px;border:0;border-radius:14px;background:#2563EB;color:#fff;display:none}
 #stop{position:fixed;right:12px;bottom:max(20px,env(safe-area-inset-bottom));padding:10px 14px;border:0;border-radius:10px;
       background:rgba(255,255,255,.18);color:#fff;font-size:14px;display:none}
</style></head><body>
<video id="v" playsinline muted autoplay></video>
<div id="bar"><span id="st">대기 중</span><span id="fps"></span></div>
<div id="warn"></div>
<div id="alert"></div>
<button id="stop">실험 종료</button>
<button id="again" onclick="location.reload()">다시 시작</button>
<div id="start">
  <div style="font-size:24px;font-weight:800">내캐리어 수취대 카메라</div>
  <p>폰을 세워 고정하고 시작을 누르세요.<br>카메라 화면이 PC로 전송되어 캐리어를 찾습니다.<br>
     실험 중에는 이 화면을 켜 둔 채로 두세요.<br>창을 닫아도 같은 링크로 다시 열면 이어서 됩니다.</p>
  <button id="go">카메라 시작</button>
  <p id="err"></p>
</div>
<canvas id="c" style="display:none"></canvas>
<script>
const KEY = new URLSearchParams(location.search).get('k') || '';
const W = 960, Q = 0.8, MIN_GAP = 80;           // 전송 해상도(가로), JPEG 품질, 최소 간격(ms)
const v = document.getElementById('v'), c = document.getElementById('c'), ctx = c.getContext('2d');
let running = true;
const warnEl = document.getElementById('warn'), stopBtn = document.getElementById('stop'),
      againBtn = document.getElementById('again');
stopBtn.onclick = async () => {
  if (!confirm('실험을 끝낼까요? PC에서 결과를 저장합니다.')) return;
  running = false;
  try { await fetch('stop?k=' + encodeURIComponent(KEY), {method:'POST'}); } catch(e) {}
  if (v.srcObject) v.srcObject.getTracks().forEach(t => t.stop());
  st.textContent = '■ 종료됨 — 결과 저장. 다시 하려면 [다시 시작]'; stopBtn.style.display = 'none';
  againBtn.style.display = 'block';
};
const st = document.getElementById('st'), fpsEl = document.getElementById('fps'), al = document.getElementById('alert');
let sent = 0, t0 = performance.now(), wake = null;

async function keepAwake(){ try{ wake = await navigator.wakeLock.request('screen'); }catch(e){} }
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible') keepAwake(); });

document.getElementById('go').onclick = async () => {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    document.getElementById('err').textContent = '이 브라우저에선 카메라를 쓸 수 없어요. https 링크로 열었는지 확인하세요.';
    return;
  }
  try {
    const s = await navigator.mediaDevices.getUserMedia({audio:false,
      video:{facingMode:{ideal:'environment'}, width:{ideal:1280}, height:{ideal:720}}});
    v.srcObject = s; await v.play();
  } catch(e) { document.getElementById('err').textContent = '카메라 권한이 필요해요: ' + e.message; return; }
  document.getElementById('start').style.display = 'none';
  stopBtn.style.display = 'block';
  keepAwake(); loop();
};

function grab(){
  const s = W / v.videoWidth; c.width = W; c.height = Math.round(v.videoHeight * s);
  ctx.drawImage(v, 0, 0, c.width, c.height);
  return new Promise(r => c.toBlob(r, 'image/jpeg', Q));
}

async function loop(){
  while (running) {
    const t = performance.now();
    if (v.videoWidth) {
      try {
        const b = await grab();
        const res = await fetch('frame?k=' + encodeURIComponent(KEY), {method:'POST', body:b,
                                headers:{'Content-Type':'image/jpeg'}});
        const j = await res.json();
        sent++;
        st.textContent = res.ok ? '● 전송 중 · 탐지 ' + (j.tracks ?? 0) + '개' : '전송 거부: ' + (j.error || res.status);
        const tg = j.target != null ? ' · 대상 #' + j.target : '';
        if (res.ok) st.textContent = '● 전송 중' + tg + ' · 탐지 ' + (j.tracks ?? 0) + '개';
        if (j.alert) { al.textContent = '🧳 ' + j.alert; al.style.display = 'block'; }
        warnEl.textContent = j.warning ? '⚠️ ' + j.warning : ''; warnEl.style.display = j.warning ? 'block' : 'none';
        if (j.stopped) { running = false; st.textContent = '■ 종료됨'; stopBtn.style.display = 'none'; againBtn.style.display = 'block'; }
      } catch(e) { st.textContent = '연결 끊김 — 재시도 중'; await new Promise(r => setTimeout(r, 1000)); }
    }
    const el = (performance.now() - t0) / 1000;
    if (el > 2) { fpsEl.textContent = (sent / el).toFixed(1) + ' fps'; sent = 0; t0 = performance.now(); }
    const gap = performance.now() - t; if (gap < MIN_GAP) await new Promise(r => setTimeout(r, MIN_GAP - gap));
  }
}
</script></body></html>
"""


class BrowserCamera:
    """cv2.VideoCapture 대체: 폰 브라우저가 보낸 JPEG 를 프레임으로 내준다.

    받은 사진은 항상 '가장 최근 것'만 남기므로 LatestFrameReader 없이 그대로 reader 로 쓴다.
    """

    def __init__(self, port=8765, host="0.0.0.0", key=None, idle_timeout=30.0):
        self.port, self.key, self.idle_timeout = port, key or secrets.token_urlsafe(8), idle_timeout
        self.cond = threading.Condition()
        self.frame, self.seq, self.read_seq, self.last_rx = None, 0, 0, None
        self.size = (0, 0)
        self.status = {"alert": None, "tracks": 0, "warning": None}   # 폰 화면에 보여줄 상태 (track_search 가 갱신)
        self.stop_requested = False                  # 폰의 [실험 종료] 버튼
        self.opened = True
        self.tunnel_proc, self.public_url = None, None
        self.httpd = ThreadingHTTPServer((host, port), self._handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    # ---- HTTP
    def _handler(cam):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):         # 요청마다 찍히는 로그는 끔
                pass

            def _send(self, code, body, ctype="application/json; charset=utf-8"):
                data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def _key_ok(self):
                return parse_qs(urlparse(self.path).query).get("k", [""])[0] == cam.key

            def do_GET(self):
                if urlparse(self.path).path in ("/", "/index.html"):
                    self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                path = urlparse(self.path).path
                if path not in ("/frame", "/stop"):
                    return self._send(404, {"error": "not found"})
                if not self._key_ok():
                    return self._send(403, {"error": "링크의 키가 맞지 않습니다. PC에 표시된 링크로 다시 여세요."})
                if path == "/stop":
                    cam.request_stop()
                    return self._send(200, {"stopped": True})
                if cam.stop_requested:
                    return self._send(200, {"stopped": True})
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 < n <= MAX_FRAME_BYTES:
                    return self._send(413, {"error": "사진 크기 오류"})
                img = cv2.imdecode(np.frombuffer(self.rfile.read(n), np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    return self._send(400, {"error": "사진을 읽지 못했습니다"})
                cam._push(img)
                self._send(200, dict(cam.status))
        return H

    def request_stop(self):
        with self.cond:
            self.stop_requested = True
            self.cond.notify_all()

    def _push(self, img):
        with self.cond:
            self.frame, self.seq, self.last_rx = img, self.seq + 1, time.perf_counter()
            self.size = (img.shape[1], img.shape[0])
            self.cond.notify_all()

    # ---- cv2.VideoCapture 와 같은 인터페이스
    def isOpened(self):
        return self.opened

    def read(self):
        """새 프레임이 올 때까지 기다린다. 폰이 idle_timeout 초 동안 안 보내면 끝난 것으로 본다."""
        with self.cond:
            while self.opened:
                if self.stop_requested:
                    return False, None
                if self.seq > self.read_seq:
                    self.read_seq = self.seq
                    return True, self.frame
                if self.last_rx is not None and time.perf_counter() - self.last_rx > self.idle_timeout:
                    return False, None
                self.cond.wait(timeout=1.0)
            return False, None

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self.size[0]
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.size[1]
        return 0                                   # FPS 는 모름 → 호출 쪽 기본값 사용

    def release(self):
        with self.cond:
            self.opened = False
            self.cond.notify_all()
        self.httpd.shutdown()
        if self.tunnel_proc:
            self.tunnel_proc.terminate()

    # ---- 링크
    def wait_first_frame(self, timeout=None):
        """새 세션의 첫 사진이 올 때까지 기다린다 (처음 연결 / 다시 연결 모두)."""
        with self.cond:
            return self.cond.wait_for(lambda: self.seq > self.read_seq or not self.opened, timeout=timeout)

    def reset_session(self):
        """[실험 종료]·연결 끊김 뒤 같은 링크로 다시 받을 준비. 서버·터널·키는 그대로 유지."""
        with self.cond:
            self.stop_requested = False
            self.last_rx = None
            self.read_seq = self.seq
            self.status["alert"] = None

    def start_tunnel(self, timeout=40.0, dns_wait=90.0):
        """cloudflared 무료 터널을 열고 https 주소를 돌려준다.

        새 trycloudflare 주소는 DNS 에 퍼지기까지 30초 정도 걸린다 → 실제로 열릴 때까지 기다렸다가 돌려준다.
        (바로 알려주면 폰에서 '사이트를 찾을 수 없음'이 뜨고, 그 실패가 폰에 잠깐 캐시되기도 함)
        """
        exe = shutil.which("cloudflared")
        if not exe:
            raise RuntimeError("cloudflared 가 없습니다. 'brew install cloudflared' 로 설치하세요.")
        for attempt in range(1, 4):                    # 무료 터널은 가끔 주소 발급이 실패함 → 재시도
            try:
                return self._start_tunnel_once(exe, timeout, dns_wait)
            except RuntimeError as e:
                if self.tunnel_proc:
                    self.tunnel_proc.terminate()
                    self.tunnel_proc = None
                if attempt == 3:
                    raise
                print(f"   터널 만들기 실패({e}) → 다시 시도 {attempt + 1}/3")
                time.sleep(2)

    def _start_tunnel_once(self, exe, timeout, dns_wait):
        self.tunnel_proc = subprocess.Popen(
            [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.port}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        found, deadline = [], time.time() + timeout

        def pump():                                # 출력에서 주소를 찾고, 이후 출력은 버린다 (버퍼 막힘 방지)
            for line in self.tunnel_proc.stdout:
                m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
                if m and not found:
                    found.append(m.group(0))
        threading.Thread(target=pump, daemon=True).start()
        while not found and time.time() < deadline and self.tunnel_proc.poll() is None:
            time.sleep(0.2)
        if not found:
            raise RuntimeError("cloudflared 터널 주소를 받지 못했습니다 (인터넷 연결 확인).")
        self.public_url = found[0]
        print(f"터널 연결됨: {self.public_url}  (주소가 퍼질 때까지 기다리는 중, 보통 30초 안쪽)")
        if not self._wait_reachable(self.public_url, dns_wait):
            print("※ 아직 이 PC에서 링크가 열리지 않습니다. 폰에서 안 열리면 30초 뒤 새로고침하세요.")
        return self.public_url

    @staticmethod
    def _wait_reachable(url, timeout):
        """공용 DNS(1.1.1.1)로 주소를 확인하고, 그 IP 로 페이지가 열리는지 본다.
        이 PC 의 DNS 는 '없음' 결과를 캐시해서 늦게 풀릴 수 있어 직접 조회한다."""
        import socket
        import ssl
        host = urlparse(url).hostname
        deadline = time.time() + timeout
        while time.time() < deadline:
            ip = _resolve_via_public_dns(host)
            if ip:
                try:
                    ctx = ssl.create_default_context()
                    with socket.create_connection((ip, 443), timeout=5) as raw:
                        with ctx.wrap_socket(raw, server_hostname=host) as tls:
                            tls.sendall(f"GET / HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n".encode())
                            if tls.recv(64).startswith(b"HTTP/1.1 200"):
                                return True
                except OSError:
                    pass
            time.sleep(3)
        return False

    def link(self, base):
        return f"{base.rstrip('/')}/?k={self.key}"


def _resolve_via_public_dns(host, server="1.1.1.1"):
    """아주 작은 DNS A 레코드 조회 (외부 패키지 없이). 실패하면 None."""
    import socket
    import struct
    q = struct.pack(">HHHHHH", 0x1234, 0x0100, 1, 0, 0, 0)
    q += b"".join(bytes([len(p)]) + p.encode() for p in host.split(".")) + b"\x00" + struct.pack(">HH", 1, 1)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(3)
            s.sendto(q, (server, 53))
            r = s.recv(512)
    except OSError:
        return None
    an = struct.unpack(">H", r[6:8])[0]
    i = len(q)
    for _ in range(an):
        i += 2 if r[i] & 0xC0 == 0xC0 else r.index(b"\x00", i) + 1 - i
        rtype, _, _, rdlen = struct.unpack(">HHIH", r[i:i + 10])
        i += 10
        if rtype == 1 and rdlen == 4:
            return ".".join(str(b) for b in r[i:i + 4])
        i += rdlen
    return None
