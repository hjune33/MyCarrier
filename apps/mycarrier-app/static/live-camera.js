/* Foreground-only camera sampling; server owns matching and alert decisions. */
(() => {
  'use strict';
  function uploadDimensions(width,height,limit=1280){if(!Number.isFinite(width)||!Number.isFinite(height)||width<=0||height<=0)throw new Error('촬영 화면을 준비하고 있어요.');const s=Math.min(1,limit/Math.max(width,height));return [Math.max(1,Math.round(width*s)),Math.max(1,Math.round(height*s))];}
  function secureCameraContext(protocol,hostname){return protocol==='https:'||['localhost','127.0.0.1','[::1]'].includes(hostname);}
  function eventDisposition(event,target,seen,now=Date.now()) {
    const id=event?.event_id,carrier=event?.carrier_id??event?.top1_id;
    if(!Number.isSafeInteger(id)||id<1||!Number.isSafeInteger(carrier)||carrier<1||event.push_sent===true||!Number.isFinite(event.similarity)||event.similarity < -1.000001||event.similarity>1.000001)return 'invalid';
    if(target&&Number(target)!==carrier)return 'other';if(seen.has(id))return 'duplicate';
    const created=Date.parse(event.created_at),age=now-created;
    return event.is_stale||event.replayed||!Number.isFinite(created)||age>5000||age < -5000?'history':'live';
  }
  function reconnectDelay(attempt){return Math.min(8000,500*2**Math.min(Math.max(attempt,0),4));}
  function cameraErrorMessage(error){
    if(['NotAllowedError','PermissionDeniedError','SecurityError'].includes(error?.name))return '카메라 권한이 차단됐어요. 아이폰 설정 > 앱 > Chrome > 카메라를 허용하고, 이 사이트의 카메라 권한도 확인해주세요.';
    if(['NotFoundError','DevicesNotFoundError'].includes(error?.name))return '사용할 카메라를 찾지 못했어요. 기기의 카메라 연결을 확인해주세요.';
    if(['NotReadableError','TrackStartError','AbortError'].includes(error?.name))return '다른 앱에서 카메라를 사용 중이거나 입력이 중단됐어요. 다른 촬영 앱을 닫고 다시 시작해주세요.';
    return error?.message||'카메라를 시작하지 못했어요. 다시 시도해주세요.';
  }
  // getUserMedia may remain pending when a permission prompt is ignored. A
  // late success must close its tracks, including after the user retries.
  function cameraDeadline(promise,milliseconds,message,onLate=()=>{}){
    return new Promise((resolve,reject)=>{
      let expired=false;
      const timer=setTimeout(()=>{expired=true;reject(new Error(message));},milliseconds);
      Promise.resolve(promise).then(value=>{clearTimeout(timer);if(expired)onLate(value);else resolve(value);},error=>{clearTimeout(timer);if(!expired)reject(error);});
    });
  }
  async function prepareCamera(mediaDevices,video,isCurrent,isHidden,permissionTimeout=20000,previewTimeout=8000){
    let stream;
    const close=s=>s.getTracks().forEach(track=>track.stop());
    try{
      // This call stays synchronous with the user's tap, before any await.
      stream=await cameraDeadline(mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:1280},height:{ideal:720}}}),permissionTimeout,'카메라 권한 응답을 기다리다 중단했어요. 권한 창을 확인하고 촬영 시작을 다시 눌러주세요.',close);
      if(!isCurrent()||isHidden()){close(stream);return null;}
      video.muted=true;video.defaultMuted=true;video.playsInline=true;video.srcObject=stream;
      await cameraDeadline(video.play(),previewTimeout,'카메라 미리보기가 시작되지 않았어요. 다른 촬영 앱을 닫고 촬영 시작을 다시 눌러주세요.');
      if(!isCurrent()||isHidden()){close(stream);if(video.srcObject===stream)video.srcObject=null;return null;}
      return stream;
    }catch(error){if(stream){close(stream);if(video.srcObject===stream)video.srcObject=null;}throw error;}
  }
  class FrameGate {
    constructor(){this.generation=0;this.inflight=false;}
    reset(){this.generation++;this.inflight=false;return this.generation;}
    enter(){if(this.inflight)return null;this.inflight=true;return this.generation;}
    current(generation){return generation===this.generation;}
    leave(generation){if(this.current(generation))this.inflight=false;}
  }
  const exported={uploadDimensions,secureCameraContext,eventDisposition,reconnectDelay,cameraErrorMessage,cameraDeadline,prepareCamera,FrameGate};
  if(typeof module==='object'&&module.exports)module.exports=exported;
  if(typeof document==='undefined')return;
  const $=id=>document.getElementById(id);
  const node=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=String(text);if(cls)n.className=cls;return n;};
  const auth={authenticated:false,auth_required:true,csrf_token:''};
  function authChanged(data){Object.assign(auth,data);const authenticated=auth.authenticated||auth.auth_required===false;
    if($('demo_login'))$('demo_login').hidden=authenticated;
    for(const section of document.querySelectorAll('[data-demo-content]'))section.hidden=!authenticated;
    if($('demo_logout'))$('demo_logout').hidden=!auth.auth_required||!authenticated;
    window.dispatchEvent(new CustomEvent('demo-auth-changed',{detail:{...auth,authenticated}}));
  }
  async function jsonResponse(response){let d;try{d=await response.json();}catch{throw new Error('서버 응답을 읽지 못했어요.');}if(!response.ok||d?.success===false){const e=new Error(typeof d.detail==='string'?d.detail:typeof d.message==='string'?d.message:'요청을 처리하지 못했어요.');e.status=response.status;e.reason=d.reason;throw e;}return d;}
  let ready;
  async function refreshAuth(){const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),10000);try{const d=await jsonResponse(await fetch('/demo/session',{credentials:'same-origin',cache:'no-store',signal:controller.signal}));authChanged(d);return d;}finally{clearTimeout(timeout);}}
  async function authorizedFetch(url,options={}) {
    await ready;const headers=new Headers(options.headers||{}),method=(options.method||'GET').toUpperCase();
    if(!['GET','HEAD','OPTIONS'].includes(method)&&auth.csrf_token)headers.set('X-CSRF-Token',auth.csrf_token);
    const controller=options.signal?null:new AbortController(),timeout=controller?setTimeout(()=>controller.abort(),15000):null;
    let response;
    try{response=await fetch(url,{...options,headers,credentials:'same-origin',signal:options.signal||controller.signal});}
    finally{if(timeout!==null)clearTimeout(timeout);}
    if(response.status===401){authChanged({authenticated:false});const error=new Error('접속이 만료됐어요. 다시 로그인해주세요.');error.status=401;throw error;}
    return response;
  }
  async function request(url,options={}){return jsonResponse(await authorizedFetch(url,options));}
  window.CarrierDemo={fetch:authorizedFetch,request,auth,refreshAuth,get ready(){return ready;}};
  ready=refreshAuth().catch(error=>{if($('demo_login_result'))$('demo_login_result').textContent=error.message;return null;});
  function setStatus(id,text,tone='neutral'){const out=$(id);if(!out)return;out.replaceChildren(node('span',text,'pill '+tone));}
  function bindAuth(){
    $('demo_login_form')?.addEventListener('submit',async e=>{e.preventDefault();$('demo_login_btn').disabled=true;setStatus('demo_login_result','접속 확인 중…');
      try{await jsonResponse(await fetch('/demo/login',{method:'POST',headers:{'Content-Type':'application/json'},credentials:'same-origin',body:JSON.stringify({password:$('demo_password').value})}));$('demo_password').value='';await refreshAuth();setStatus('demo_login_result','접속했어요.','ok');}
      catch(error){setStatus('demo_login_result',error.message,'bad');}finally{$('demo_login_btn').disabled=false;}
    });
    $('demo_logout')?.addEventListener('click',async()=>{try{await request('/demo/logout',{method:'POST'});authChanged({authenticated:false,csrf_token:''});}catch(error){setStatus('demo_login_result',error.message,'bad');}});
  }
  class LiveController {
    constructor(){this.gate=new FrameGate();this.stream=null;this.session=null;this.active=false;this.abort=null;this.viewerGeneration=0;this.socket=null;this.seen=new Set();this.lastEvent=0;this.carriers=[];this.authenticated=false;this.reconnectTimer=null;
      this.video=$('camera_video');this.overlay=$('camera_overlay');this.capture=document.createElement('canvas');
      $('camera_start').addEventListener('click',()=>this.start());$('camera_stop').addEventListener('click',()=>this.stop('촬영을 종료했어요.',true));
      $('live_refresh').addEventListener('click',()=>this.refreshSessions());$('live_watch').addEventListener('click',()=>this.watch());$('live_unwatch').addEventListener('click',()=>this.unwatch());
      $('live_target').addEventListener('change',()=>this.unwatch('알림 대상이 바뀌었어요. 다시 연결해주세요.'));
      $('live_sessions').addEventListener('change',()=>this.unwatch('카메라가 바뀌었어요. 다시 연결해주세요.'));
      document.addEventListener('visibilitychange',()=>{if(document.hidden&&(!this.starting||this.video.srcObject))this.stop('화면을 벗어나 촬영을 멈췄어요. 돌아오면 촬영 재개를 눌러주세요.',false);});
      window.addEventListener('pagehide',()=>this.stop('촬영이 중단됐어요.',false));
      window.addEventListener('orientationchange',()=>{if(this.active){this.needResume=true;this.clearOverlay();}});
      window.addEventListener('demo-auth-changed',e=>{this.authenticated=e.detail.authenticated;if(!this.authenticated){this.stop('다시 로그인해주세요.',false);this.unwatch('접속이 만료됐어요.');}else {if(!this.active&&!this.starting)setStatus('camera_status','카메라가 꺼져 있어요.');this.refreshSessions();}});
      this.video.addEventListener('resize',()=>{const dims=[this.video.videoWidth,this.video.videoHeight].join('x');if(this.active&&this.videoDims&&this.videoDims!==dims){this.needResume=true;this.clearOverlay();}this.videoDims=dims;});
    }
    setCarriers(items){this.carriers=items;const select=$('live_target'),selected=select.value;select.replaceChildren();const empty=node('option','알림 받을 캐리어 선택');empty.value='';select.append(empty);
      for(const c of items){if(c.compatible_model===false||c.live_compatible!==true)continue;const o=node('option',c.display_name||'캐리어 #'+c.carrier_id);o.value=String(c.carrier_id);select.append(o);}
      if([...select.options].some(o=>o.value===selected))select.value=selected;else if(this.watchTarget)this.unwatch('등록 목록이 바뀌었어요. 알림 대상을 다시 선택해주세요.');
    }
    async refreshSessions(){try{await ready;if(!(auth.authenticated||auth.auth_required===false))return;const d=await request('/live/sessions'),items=Array.isArray(d)?d:d.sessions||[],select=$('live_sessions'),previous=select.value;select.replaceChildren();const empty=node('option','촬영 중인 카메라 선택');empty.value='';select.append(empty);
      for(const s of items){if(s.status!=='active'||s.publisher_lease_expired)continue;const time=new Date(s.created_at).toLocaleTimeString('ko-KR',{hour:'2-digit',minute:'2-digit'}),o=node('option',(s.can_publish?'내 카메라':'팀 카메라')+' · '+time);o.value=s.session_id;select.append(o);}
      if([...select.options].some(o=>o.value===previous))select.value=previous;else if(select.options.length===2)select.selectedIndex=1;
      setStatus('live_status',items.some(s=>s.status==='active'&&!s.publisher_lease_expired)?'카메라와 알림 대상을 선택해주세요.':'아이폰에서 촬영을 먼저 시작해주세요.');
    }catch(error){setStatus('live_status',error.message,'bad');}}
    clearOverlay(){const c=this.overlay.getContext('2d');c.clearRect(0,0,this.overlay.width,this.overlay.height);}
    async start(){
      if(this.active||this.starting)return;if(!secureCameraContext(location.protocol,location.hostname)||!navigator.mediaDevices?.getUserMedia){setStatus('camera_status','카메라는 HTTPS 주소에서 열어주세요. 일반 HTTP 주소에서는 브라우저가 카메라를 차단해요.','bad');return;}
      this.starting=true;$('camera_start').disabled=true;$('camera_stop').disabled=false;const generation=this.gate.reset();setStatus('camera_status','후면 카메라 권한을 확인하고 있어요.');
      try{
        const stream=await prepareCamera(navigator.mediaDevices,this.video,()=>this.gate.current(generation),()=>document.hidden);
        if(!stream){if(this.gate.current(generation))this.stop('화면으로 돌아온 뒤 촬영 시작을 다시 눌러주세요.',false);return;}
        this.stream=stream;
        for(const track of stream.getVideoTracks()){track.addEventListener('ended',()=>{if(this.active)this.stop('카메라가 중단됐어요. 다시 시작해주세요.',false);});track.addEventListener('mute',()=>{if(this.active)this.stop('카메라 입력이 멈췄어요. 촬영 재개를 눌러주세요.',false);});}
        const creatingNew=!this.session;
        let result;
        try{result=this.session?await request('/live/sessions/'+this.session.session_id+'/resume',{method:'POST'}):await request('/live/sessions',{method:'POST'});}
        catch(error){
          if(error.status!==409)throw error;
          const listing=await request('/live/sessions'),own=(listing.sessions||[]).find(s=>s.can_publish&&s.status==='active');
          if(!own)throw error;result=await request('/live/sessions/'+own.session_id+'/resume',{method:'POST'});
        }
        if(!this.gate.current(generation)){stream.getTracks().forEach(t=>t.stop());if(creatingNew)request('/live/sessions/'+result.session_id,{method:'DELETE'}).catch(()=>{});return;}
        this.session=result;this.sequence=result.sequence??-1;this.active=true;this.needResume=false;this.videoDims=[this.video.videoWidth,this.video.videoHeight].join('x');$('camera_stop').disabled=false;$('camera_start').textContent='촬영 재개';setStatus('camera_status','촬영 중 · 캐리어가 보이면 확인해요.','ok');this.refreshSessions();this.loop(generation);
      }catch(error){if(this.gate.current(generation)){this.stop(cameraErrorMessage(error),false);setStatus('camera_status',cameraErrorMessage(error),'bad');}}
      finally{if(this.gate.current(generation)){this.starting=false;$('camera_start').disabled=this.active;}}
    }
    stop(message,endSession=false){this.active=false;this.starting=false;const stoppedGeneration=this.gate.reset();this.abort?.abort();this.abort=null;for(const stream of new Set([this.stream,this.video.srcObject]))stream?.getTracks().forEach(t=>t.stop());this.stream=null;this.video.srcObject=null;this.clearOverlay();$('camera_start').disabled=false;$('camera_stop').disabled=true;
      if(message)setStatus('camera_status',message);
      if(!endSession&&this.session&&(auth.authenticated||auth.auth_required===false)){
        const id=this.session.session_id;
        request('/live/sessions/'+id+'/resume',{method:'POST',keepalive:true}).then(result=>{if(this.gate.current(stoppedGeneration)&&!this.active)this.session=result;}).catch(()=>{});
      }
      if(endSession&&this.session){const id=this.session.session_id;this.session=null;$('camera_start').textContent='촬영 시작';request('/live/sessions/'+id,{method:'DELETE'}).then(()=>this.refreshSessions()).catch(error=>setStatus('camera_status',error.message,'bad'));}
    }
    async resume(){this.session=await request('/live/sessions/'+this.session.session_id+'/resume',{method:'POST'});this.sequence=this.session.sequence??-1;this.needResume=false;this.clearOverlay();}
    async loop(generation){let failures=0;
      while(this.active&&this.gate.current(generation)&&!document.hidden){const started=performance.now();
        try{
          if(this.needResume)await this.resume();if(!this.active||!this.gate.current(generation))break;
          if(!this.video.videoWidth||!this.video.videoHeight){await new Promise(r=>setTimeout(r,250));continue;}
          const token=this.gate.enter();if(token===null)break;
          try{
            const [w,h]=uploadDimensions(this.video.videoWidth,this.video.videoHeight);this.capture.width=w;this.capture.height=h;this.capture.getContext('2d').drawImage(this.video,0,0,w,h);const captured=performance.now();
            const blob=await new Promise((resolve,reject)=>this.capture.toBlob(b=>b?resolve(b):reject(new Error('촬영 이미지를 만들지 못했어요.')),'image/jpeg',.8));
            if(!this.gate.current(generation)||!this.active)break;if(blob.size>1024*1024)throw new Error('촬영 이미지가 커서 보류했어요. 화면을 단순하게 조정해주세요.');
            const sequence=++this.sequence,body=new FormData();body.append('file',blob,'frame.jpg');body.append('segment_id',String(this.session.segment_id));body.append('sequence',String(sequence));body.append('ticket',this.session.ticket);
            const controller=new AbortController();this.abort=controller;const timeout=setTimeout(()=>controller.abort(),2000);let d;
            try{d=await request('/live/sessions/'+this.session.session_id+'/frames',{method:'POST',body,signal:controller.signal});}finally{clearTimeout(timeout);if(this.abort===controller)this.abort=null;}
            if(!this.gate.current(generation)||!this.active)break;this.session.ticket=d.next_ticket||d.ticket;failures=0;
            if(performance.now()-captured<=2000&&d.sequence===sequence)this.drawResult(d);else this.clearOverlay();
            setStatus('camera_status',d.status==='processed'?'촬영 중 · 같은 캐리어가 반복 확인되면 알려드려요.':d.status==='gallery_empty'?'영상에서 찾을 캐리어를 먼저 등록해주세요.':d.status==='crowded'?'캐리어가 많아 판정을 잠시 보류했어요.':'촬영 중 · 선명한 캐리어를 기다리고 있어요.',d.status==='processed'?'ok':'neutral');
          }finally{this.gate.leave(token);}
        }catch(error){if(!this.gate.current(generation)||!this.active)break;this.clearOverlay();if(error.status===401){this.stop('다시 로그인해주세요.',false);break;}
          if(error.status===429&&error.reason==='frame_rate_limit'){setStatus('camera_status','촬영 간격을 맞추고 있어요.');await new Promise(r=>setTimeout(r,150));continue;}
          this.needResume=true;failures++;setStatus('camera_status',error.name==='AbortError'?'연결이 느려 오래된 프레임을 버렸어요. 다시 연결 중…':error.status===409?'연결을 새로 맞추고 있어요.':error.message||'연결이 끊겼어요. 다시 연결 중…');
          if(error.status===404){this.stop('촬영 세션이 종료됐어요. 새로 시작해주세요.',false);this.session=null;break;}
          await new Promise(r=>setTimeout(r,reconnectDelay(failures-1)));
        }
        if(this.active&&this.gate.current(generation))await new Promise(r=>setTimeout(r,Math.max(0,500-(performance.now()-started))));
      }
    }
    drawResult(d){if(!Number.isFinite(d.width)||!Number.isFinite(d.height))return;this.overlay.width=d.width;this.overlay.height=d.height;this.clearOverlay();const c=this.overlay.getContext('2d');c.font=Math.max(14,d.width/45)+'px sans-serif';c.lineWidth=Math.max(2,d.width/500);
      for(const detection of d.detections||[]){const b=detection.xyxy;if(!Array.isArray(b)||b.length!==4||!b.every(Number.isFinite))continue;const [x1,y1,x2,y2]=b;c.strokeStyle=detection.confirmed?'#63deb0':'#82c4ff';c.strokeRect(x1,y1,x2-x1,y2-y1);
        const label=(detection.top1_id?'후보 #'+detection.top1_id:'캐리어')+(Number.isFinite(detection.similarity)?' · '+detection.similarity.toFixed(3):'')+(detection.confirmed?' · 반복 확인':' · '+(detection.confirming_observations||0)+'/3');
        const labelWidth=Math.min(d.width,c.measureText(label).width+12),x=Math.max(0,Math.min(x1,d.width-labelWidth)),y=Math.max(22,y1);c.fillStyle='rgba(10,25,40,.9)';c.fillRect(x,y-22,labelWidth,25);c.fillStyle='#fff';c.fillText(label,x+6,y-3,Math.max(1,labelWidth-12));}
    }
    unwatch(message='알림 연결을 종료했어요.'){++this.viewerGeneration;this.watchSession=null;this.watchTarget=null;clearTimeout(this.reconnectTimer);this.reconnectTimer=null;if(this.socket){this.socket.onclose=null;this.socket.close();this.socket=null;}$('live_watch').disabled=false;$('live_unwatch').disabled=true;setStatus('live_status',message);}
    watch(){this.unwatch('알림 연결 중…');const sessionId=$('live_sessions').value,target=$('live_target').value;if(!sessionId||!target){setStatus('live_status','촬영 카메라와 알림 받을 캐리어를 선택해주세요.','bad');return;}
      this.watchSession=sessionId;this.watchTarget=target;this.seen=new Set();const key='mycarrier-event:'+sessionId+':'+target;try{this.lastEvent=Number(sessionStorage.getItem(key))||0;}catch{this.lastEvent=0;}
      const generation=this.viewerGeneration;$('live_watch').disabled=true;$('live_unwatch').disabled=false;this.openSocket(generation,0,key);
    }
    openSocket(generation,attempt,key){if(generation!==this.viewerGeneration||document.hidden||!(auth.authenticated||auth.auth_required===false))return;
      const url=new URL('/live/sessions/'+this.watchSession+'/events',location.href);url.protocol=location.protocol==='https:'?'wss:':'ws:';url.searchParams.set('after_event_id',String(this.lastEvent));url.searchParams.set('carrier_id',this.watchTarget);
      const ws=new WebSocket(url);this.socket=ws;ws.onopen=()=>{if(generation!==this.viewerGeneration){ws.close();return;}setStatus('live_status','알림 연결됨 · 선택한 캐리어를 기다리고 있어요.','ok');};
      ws.onmessage=e=>{if(generation!==this.viewerGeneration)return;let d;try{d=JSON.parse(e.data);}catch{return;}if(d.type==='event')this.showEvent(d.event,key);else if(d.type==='heartbeat'&&d.status!=='active')this.unwatch('촬영이 종료됐어요. 다른 카메라를 선택해주세요.');};
      ws.onclose=async e=>{if(generation!==this.viewerGeneration)return;this.socket=null;if([1008,4401,4403].includes(e.code)){try{await refreshAuth();}catch{}if(!(auth.authenticated||auth.auth_required===false)){this.unwatch('다시 로그인해주세요.');return;}}
        setStatus('live_status','알림 연결이 끊겼어요. 다시 연결 중…');this.reconnectTimer=setTimeout(()=>this.openSocket(generation,attempt+1,key),reconnectDelay(attempt));};
      ws.onerror=()=>{if(generation===this.viewerGeneration)setStatus('live_status','알림 연결을 확인하고 있어요.');};
    }
    showEvent(event,key){const disposition=eventDisposition(event,this.watchTarget,this.seen);if(['invalid','other','duplicate'].includes(disposition))return;this.seen.add(event.event_id);this.lastEvent=Math.max(this.lastEvent,event.event_id);try{sessionStorage.setItem(key,String(this.lastEvent));}catch{}
      const list=$('live_notifications'),card=node('article',undefined,'carrier'),name=this.carriers.find(c=>String(c.carrier_id)===String(event.carrier_id??event.top1_id));
      card.append(node('span',disposition==='live'?'유사한 캐리어 발견':event.is_stale?'이전 등록 기준의 기록':'이전 발견 기록','pill '+(disposition==='live'?'ok':'neutral')),
        node('h3',name?.display_name||'캐리어 #'+(event.carrier_id??event.top1_id)),node('p','코사인 유사도 '+event.similarity.toFixed(4)+' · '+new Date(event.created_at).toLocaleTimeString('ko-KR'),'muted'),node('p','등록한 캐리어와 같은 실물인지 직접 확인해주세요. 실제 푸시는 전송하지 않아요.','hint'));
      card.dataset.eventId=String(event.event_id);list.querySelector('[data-event-id="'+event.event_id+'"]')?.remove();list.prepend(card);while(list.children.length>20)list.lastElementChild.remove();if(disposition==='live')setStatus('live_status','등록한 캐리어와 유사한 물체를 발견했어요.','ok');
    }
  }
  function init(){bindAuth();const controller=new LiveController();window.CarrierLive={...exported,setCarriers:items=>controller.setCarriers(items),controller};
    ready.then(()=>{controller.authenticated=auth.authenticated||auth.auth_required===false;if(controller.authenticated)controller.refreshSessions();});
    document.addEventListener('visibilitychange',()=>{if(!document.hidden&&controller.watchSession&&controller.watchTarget&&!controller.socket&&controller.authenticated){const key='mycarrier-event:'+controller.watchSession+':'+controller.watchTarget;controller.openSocket(controller.viewerGeneration,0,key);}});
  }
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init,{once:true});else init();
})();
