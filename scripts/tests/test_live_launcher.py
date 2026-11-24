"""A busy port must never publish an unrelated local service."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import time

import httpx

import pytest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('live_demo_launcher_tested',ROOT/'scripts/run_live_demo.py')
launcher=importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_reservation_is_loopback_and_exclusive():
    listener=launcher.reserve_loopback_port(0)
    try:
        address,port=listener.getsockname()
        assert address=='127.0.0.1'
        with pytest.raises(OSError):launcher.reserve_loopback_port(port)
    finally:
        listener.close()
    replacement=launcher.reserve_loopback_port(port)
    replacement.close()


@pytest.mark.parametrize('tunnel',[False,True])
def test_busy_port_stops_before_credentials_model_or_tunnel(tmp_path,tunnel):
    listener=launcher.reserve_loopback_port(0)
    marker=tmp_path/'tunnel-was-started'
    fake=tmp_path/'fake-cloudflared'
    fake.write_text('#!/bin/sh\ntouch "'+str(marker)+'"\n')
    fake.chmod(0o755)
    folder=tmp_path/'must-not-create-state'
    command=[sys.executable,str(ROOT/'scripts/run_live_demo.py'),'--port',str(listener.getsockname()[1]),
             '--data-dir',str(folder)]
    if tunnel:command+=['--tunnel','--cloudflared',str(fake)]
    try:result=subprocess.run(command,capture_output=True,text=True,timeout=10)
    finally:listener.close()
    assert result.returncode==2
    assert 'no tunnel was started' in result.stderr
    assert not folder.exists() and not marker.exists()
    assert 'application startup' not in result.stderr


def test_reserved_socket_is_actually_served_by_uvicorn(tmp_path):
    listener=launcher.reserve_loopback_port(0)
    port=listener.getsockname()[1]
    listener.close()
    # Inject only a tiny local ASGI app; no weights, GPU, tunnel or dataset.
    program='''import runpy,sys,types
from fastapi import FastAPI
module=types.ModuleType('main');module.app=FastAPI()
module.app.get('/')(lambda:{'reserved_socket_served':True})
sys.modules['main']=module
sys.argv=[sys.argv[1],'--port',sys.argv[2],'--data-dir',sys.argv[3]]
runpy.run_path(sys.argv[0],run_name='__main__')
'''
    process=subprocess.Popen([sys.executable,'-c',program,str(ROOT/'scripts/run_live_demo.py'),str(port),str(tmp_path/'state')],
                             stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
    try:
        until=time.monotonic()+10
        while time.monotonic()<until:
            if process.poll() is not None:pytest.fail(process.stderr.read())
            try:
                response=httpx.get('http://127.0.0.1:'+str(port),timeout=.3,trust_env=False)
                if response.status_code==200:
                    assert response.json()=={'reserved_socket_served':True}
                    break
            except httpx.HTTPError:pass
            time.sleep(.05)
        else:pytest.fail('Reserved local socket was never served')
    finally:
        process.terminate()
        process.wait(timeout=10)
