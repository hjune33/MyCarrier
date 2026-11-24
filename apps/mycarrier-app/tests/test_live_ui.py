"""Synthetic frontend contracts; these do not claim real Safari/camera QA."""
from html.parser import HTMLParser
from pathlib import Path
import shutil
import subprocess

import pytest

APP=Path(__file__).resolve().parents[1]


def js(filename, assertions):
    node=shutil.which('node')
    if not node:
        pytest.skip('Node is needed for frontend behavior checks')
    program="const assert=require('node:assert/strict');const ui=require(process.argv[1]);\n"+assertions
    result=subprocess.run([node,'-e',program,str(APP/'static'/filename)],text=True,capture_output=True)
    assert result.returncode==0,result.stdout+result.stderr


def test_roi_normalization_rejects_nonfinite_or_empty_coordinates():
    js('roi-editor.js',"""
for(const b of [null,[],[0,0,0,10],[0,0,10,0],[0,0,Infinity,5],[0,0,'4',5]])assert.equal(ui.normalizeBox(b,100,100),null);
assert.deepEqual(ui.normalizeBox([90,80,-5,-8],100,100),[0,0,90,80]);
assert.equal(ui.normalizeBox([0,0,10,10],0,100),null);
""")


def test_roi_pointer_coordinates_use_rendered_image_dimensions():
    js('roi-editor.js',"""
const rect={left:10,top:20,width:200,height:400};
assert.deepEqual(ui.pointToImage(110,220,rect,1000,2000),[500,1000]);
assert.deepEqual(ui.pointToImage(-10,600,rect,1000,2000),[0,2000]);
assert.equal(ui.pointToImage(1,2,{left:0,top:0,width:0,height:5},100,100),null);
""")


def test_roi_move_preserves_box_size_at_every_image_edge():
    js('roi-editor.js',"""
assert.deepEqual(ui.moveBox([10,20,60,70],-100,-100,100,100),[0,0,50,50]);
assert.deepEqual(ui.moveBox([10,20,60,70],100,100,100,100),[50,50,100,100]);
assert.deepEqual(ui.fitCanvas(3000,4000),[768,1024]);assert.deepEqual(ui.fitCanvas(40,80),[40,80]);
""")


def test_camera_dimensions_preserve_portrait_and_do_not_upscale():
    js('live-camera.js',"""
assert.deepEqual(ui.uploadDimensions(1920,1080),[1280,720]);
assert.deepEqual(ui.uploadDimensions(1080,1920),[720,1280]);
assert.deepEqual(ui.uploadDimensions(640,480),[640,480]);
for(const d of [[0,200],[200,0],[NaN,200]])assert.throws(()=>ui.uploadDimensions(...d));
""")


def test_camera_requires_https_except_loopback():
    js('live-camera.js',"""
assert.equal(ui.secureCameraContext('https:','example.test'),true);
assert.equal(ui.secureCameraContext('http:','localhost'),true);
assert.equal(ui.secureCameraContext('http:','192.168.0.12'),false);
assert.equal(ui.secureCameraContext('http:','example.test'),false);
""")


def test_single_inflight_frame_and_old_completion_cannot_unlock_new_generation():
    js('live-camera.js',"""
const gate=new ui.FrameGate(),a=gate.enter();assert.equal(a,0);assert.equal(gate.enter(),null);
gate.reset();const b=gate.enter();assert.equal(b,1);gate.leave(a);assert.equal(gate.enter(),null);
assert.equal(gate.current(a),false);gate.leave(b);assert.equal(gate.enter(),1);
""")


def test_notification_replay_stale_and_duplicate_are_not_new_alerts():
    js('live-camera.js',"""
const now=Date.parse('2026-11-23T10:00:00Z'),base={event_id:4,carrier_id:2,similarity:.83,created_at:'2026-11-23T10:00:00Z',push_sent:false},seen=new Set();
assert.equal(ui.eventDisposition(base,'2',seen,now),'live');
assert.equal(ui.eventDisposition({...base,replayed:true},'2',seen,now),'history');
assert.equal(ui.eventDisposition({...base,is_stale:true},'2',seen,now),'history');
assert.equal(ui.eventDisposition({...base,created_at:'2026-11-23T09:59:00Z'},'2',seen,now),'history');
assert.equal(ui.eventDisposition(base,'3',seen,now),'other');seen.add(4);assert.equal(ui.eventDisposition(base,'2',seen,now),'duplicate');
""")


def test_invalid_server_events_do_not_create_alerts():
    js('live-camera.js',"""
const e={event_id:1,carrier_id:2,similarity:.8,created_at:new Date().toISOString()},seen=new Set();
for(const event of [null,{}, {...e,similarity:NaN},{...e,similarity:'0.9'},{...e,event_id:0},{...e,carrier_id:0},{...e,push_sent:true}])assert.equal(ui.eventDisposition(event,2,seen),'invalid');
""")


def test_reconnection_backoff_is_bounded():
    js('live-camera.js',"""
assert.equal(ui.reconnectDelay(0),500);assert.equal(ui.reconnectDelay(1),1000);
assert.equal(ui.reconnectDelay(10),8000);assert.equal(ui.reconnectDelay(-5),500);
""")


class Page(HTMLParser):
    def __init__(self,text):
        super().__init__();self.ids={};self.labels=[];self.feed(text)
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if 'id' in attrs:
            assert attrs['id'] not in self.ids
            self.ids[attrs['id']]=(tag,attrs)
        if tag=='label' and 'for' in attrs:self.labels.append(attrs['for'])


def test_live_camera_and_login_controls_are_accessible_and_foreground_only():
    text=(APP/'index.html').read_text();page=Page(text)
    assert set(page.labels)<=set(page.ids)
    video=page.ids['camera_video'][1]
    assert all(x in video for x in ['playsinline','muted','autoplay'])
    for name in ['camera_start','camera_stop','live_target','live_sessions','live_watch','live_unwatch','demo_password','front_roi','side_roi','search_roi']:
        assert name in page.ids
    assert page.ids['demo_password'][1]['type']=='password'
    assert '화면 잠금' in text and '실제 푸시는 전송하지 않아요' in text
    assert text.index('/static/live-camera.js')<text.index('/static/roi-editor.js')


def test_new_scripts_are_syntax_valid_and_use_no_html_string_injection():
    node=shutil.which('node')
    if not node:pytest.skip('Node syntax checks unavailable')
    for name in ['live-camera.js','roi-editor.js']:
        p=APP/'static'/name
        subprocess.run([node,'--check',str(p)],check=True,capture_output=True)
        source=p.read_text()
        assert 'innerHTML' not in source and 'insertAdjacentHTML' not in source
    page=(APP/'index.html').read_text()
    assert "body.append('rois',JSON.stringify(rois))" in page
    assert "body.append('roi',JSON.stringify(roi))" in page
    assert 'window.CarrierDemo.fetch' in page


def test_roi_editor_requires_confirmation_and_ignores_stale_file_responses():
    node=shutil.which('node')
    if not node:pytest.skip('Node behavior checks unavailable')
    program=r"""
const assert=require('node:assert/strict');
class Element {
 constructor(tag){this.tag=tag;this.children=[];this.width=100;this.height=100;this.hidden=false;this.value='';this.disabled=false;}
 append(...n){this.children.push(...n);}replaceChildren(...n){this.children=[...n];}setAttribute(){}addEventListener(){}focus(){}setPointerCapture(){}
 getBoundingClientRect(){return {left:0,top:0,width:100,height:100};}
 getContext(){return {clearRect(){},drawImage(){},strokeRect(){},fillRect(){}};}
}
global.document={createElement:tag=>new Element(tag)};
let requests=[];
global.window={CarrierDemo:{request:(url,options)=>new Promise(resolve=>requests.push({resolve,options}))}};
global.Image=class {constructor(){this.width=200;this.height=400;}decode(){return Promise.resolve();}};
require(process.argv[1]);
(async()=>{
 const Editor=window.CarrierROI.ROIEditor,editor=new Editor(new Element('div'));
 const a=editor.load(new Blob(['first'])),b=editor.load(new Blob(['second']));
 const payload=sha=>({source_sha256:sha.repeat(64),width:200,height:400,preview:'data:image/jpeg;base64,eA==',candidates:[{box:[20,40,180,360]}]});
 requests[1].resolve(payload('2'));await b;
 assert.equal(editor.payload.source_sha256,'2'.repeat(64));assert.equal(editor.spec(),null);
 editor.confirmSelection();assert.deepEqual(editor.spec(),{source_sha256:'2'.repeat(64),box:[20,40,180,360]});
 requests[0].resolve(payload('1'));await a;assert.equal(editor.spec().source_sha256,'2'.repeat(64));
 editor.key({key:'ArrowRight',preventDefault(){},shiftKey:false});assert.equal(editor.spec(),null);
 const c=editor.load(new Blob(['no detector']));assert.equal(editor.spec(),null);assert.equal(editor.busy,true);
 requests[2].resolve({...payload('3'),candidates:[]});await c;
 assert.equal(editor.box,null);assert.equal(editor.confirm.disabled,true);assert.equal(editor.spec(),null);
 editor.pointerDown({clientX:10,clientY:10,button:0,pointerId:1,preventDefault(){}});
 editor.pointerMove({clientX:60,clientY:80,preventDefault(){}});
 editor.confirmSelection();assert.deepEqual(editor.spec().box,[20,40,120,320]);
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
    result=subprocess.run([node,'-e',program,str(APP/'static/roi-editor.js')],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr


def test_search_scope_keeps_full_frame_legacy_and_roi_gallery_separate():
    node=shutil.which('node')
    if not node:pytest.skip('Node behavior checks unavailable')
    program=r"""
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const source=fs.readFileSync(process.argv[1],'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
const context={module:{exports:{}}};vm.runInNewContext(source,context);const ui=context.module.exports;
const legacy={compatible_model:true,live_compatible:false,image_metadata:[{},{}]};
const roi={compatible_model:true,live_compatible:true,image_metadata:[{roi:{}},{roi:{}}]};
const stale={compatible_model:true,live_compatible:false,image_metadata:[{roi:{}},{roi:{}}]};
assert.equal(ui.searchableForMode(legacy,'legacy'),true);assert.equal(ui.searchableForMode(legacy,'roi'),false);
assert.equal(ui.searchableForMode(roi,'roi'),true);assert.equal(ui.searchableForMode(roi,'legacy'),false);
assert.equal(ui.searchableForMode(stale,'legacy'),false);assert.equal(ui.searchableForMode(stale,'roi'),false);
assert.equal(ui.searchableForMode({...legacy,compatible_model:false},'legacy'),false);
assert.equal(ui.defaultSearchMode('roi',false,[legacy]),'legacy');
assert.equal(ui.defaultSearchMode('legacy',false,[legacy,roi]),'roi');
assert.equal(ui.defaultSearchMode('legacy',true,[legacy,roi]),'legacy');
assert.equal(ui.defaultSearchMode('roi',true,[legacy]),'roi');
"""
    result=subprocess.run([node,'-e',program,str(APP/'index.html')],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr


def test_legacy_search_mode_is_explicit_and_omits_roi_request_field():
    html=(APP/'index.html').read_text();page=Page(html)
    assert page.ids['search_mode'][0]=='select'
    assert '영역 지정 등록 캐리어' in html and '기존 사진 등록 캐리어' in html
    assert "if(roiMode)body.append('roi',JSON.stringify(roi))" in html
    assert "$('search_roi').hidden=!roiMode" in html
    assert "state.searchModeChosen=true" in html


def test_camera_starts_in_tap_and_preserves_rear_camera_without_microphone():
    js('live-camera.js',r"""
(async()=>{
 let called=false,stopped=0;
 const stream={getTracks:()=>[{stop(){stopped++;}}]};
 const media={getUserMedia(options){called=true;assert.equal(options.audio,false);assert.equal(options.video.facingMode.ideal,'environment');return Promise.resolve(stream);}};
 const video={play:()=>Promise.resolve()};
 const pending=ui.prepareCamera(media,video,()=>true,()=>false,100,100);
 assert.equal(called,true);assert.equal(await pending,stream);assert.equal(video.srcObject,stream);
 assert.equal(video.muted,true);assert.equal(video.playsInline,true);assert.equal(stopped,0);
})().catch(e=>{console.error(e);process.exitCode=1;});
""")


def test_camera_permission_timeout_releases_late_stream_and_allows_retry():
    js('live-camera.js',r"""
(async()=>{
 let resolve,stopped=0;
 const stream={getTracks:()=>[{stop(){stopped++;}}]};
 const media={getUserMedia:()=>new Promise(r=>resolve=r)},video={play:()=>Promise.resolve()};
 await assert.rejects(ui.prepareCamera(media,video,()=>true,()=>false,5,50),/권한 응답/);
 resolve(stream);await new Promise(r=>setTimeout(r,0));
 assert.equal(stopped,1);assert.equal(video.srcObject,undefined);
 assert.equal(await ui.prepareCamera({getUserMedia:()=>Promise.resolve(stream)},video,()=>true,()=>false,50,50),stream);
})().catch(e=>{console.error(e);process.exitCode=1;});
""")


def test_camera_cancelled_or_hidden_while_waiting_never_attaches_stream():
    js('live-camera.js',r"""
(async()=>{
 for(const [current,hidden] of [[false,false],[true,true]]){
  let stopped=0,played=false;const stream={getTracks:()=>[{stop(){stopped++;}}]},video={play(){played=true;return Promise.resolve();}};
  assert.equal(await ui.prepareCamera({getUserMedia:()=>Promise.resolve(stream)},video,()=>current,()=>hidden,50,50),null);
  assert.equal(stopped,1);assert.equal(played,false);assert.equal(video.srcObject,undefined);
 }
})().catch(e=>{console.error(e);process.exitCode=1;});
""")


def test_preview_timeout_and_rejection_release_camera_before_retry():
    js('live-camera.js',r"""
(async()=>{
 for(const play of [()=>new Promise(()=>{}),()=>Promise.reject(new Error('play rejected'))]){
  let stopped=0;const stream={getTracks:()=>[{stop(){stopped++;}}]},video={play};
  await assert.rejects(ui.prepareCamera({getUserMedia:()=>Promise.resolve(stream)},video,()=>true,()=>false,50,5));
  assert.equal(stopped,1);assert.equal(video.srcObject,null);
 }
})().catch(e=>{console.error(e);process.exitCode=1;});
""")


def test_late_preview_completion_does_not_clear_a_new_camera():
    js('live-camera.js',r"""
(async()=>{
 let resolve,stopped=0,current=true;
 const stream={getTracks:()=>[{stop(){stopped++;}}]},newStream={new:true};
 const video={play:()=>new Promise(r=>resolve=r)};
 const pending=ui.prepareCamera({getUserMedia:()=>Promise.resolve(stream)},video,()=>current,()=>false,50,50);
 await new Promise(r=>setTimeout(r,0));current=false;video.srcObject=newStream;resolve();
 assert.equal(await pending,null);assert.equal(stopped,1);assert.equal(video.srcObject,newStream);
})().catch(e=>{console.error(e);process.exitCode=1;});
""")


def test_camera_permission_failures_have_actionable_iphone_chrome_message():
    js('live-camera.js',r"""
assert.match(ui.cameraErrorMessage({name:'NotAllowedError'}),/Chrome/);
assert.match(ui.cameraErrorMessage({name:'NotReadableError'}),/다른 앱/);
assert.match(ui.cameraErrorMessage({name:'NotFoundError'}),/찾지 못/);
assert.equal(ui.cameraErrorMessage(new Error('specific')),'specific');
""")


def test_camera_surface_recovers_after_initial_auth_network_failure():
    node=shutil.which('node')
    if not node:pytest.skip('Node behavior checks unavailable')
    program=r"""
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const elements=new Map();const element=id=>{if(!elements.has(id))elements.set(id,{hidden:false,disabled:true,addEventListener(){}});return elements.get(id);};
let refreshes=0,carriersLoaded=false;
const controller={active:false,starting:false,setCarriers(items){assert.equal(items.length,0);carriersLoaded=true;}};
const demo={auth:{authenticated:false,auth_required:true},ready:Promise.resolve(null),async refreshAuth(){refreshes++;this.auth.authenticated=true;},async request(path){assert.equal(path,'/carriers');return [];}};
const window={CarrierDemo:demo,CarrierLive:{controller},addEventListener(){}};window.top=window;
const context={window,URL,location:{href:'https://demo.invalid/static/flutter-camera.html?mode=camera'},document:{readyState:'complete',getElementById:element},setTimeout(){return 1;},clearTimeout(){}};
vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),context);
setImmediate(()=>{assert.equal(refreshes,1);assert.equal(carriersLoaded,true);assert.equal(element('camera_start').disabled,false);assert.equal(element('connection_error').hidden,true);});
"""
    result=subprocess.run([node,'-e',program,str(APP/'static/flutter-camera.js')],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
