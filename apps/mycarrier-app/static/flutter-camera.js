/* Same-origin Flutter surface. All capture and matching stays in the existing
 * live-camera.js client/server; no threshold or tracking policy is copied. */
(() => {
  'use strict';
  const mode = new URL(location.href).searchParams.get('mode');
  document.getElementById('standalone_header').hidden = window.top !== window;
  document.getElementById('camera_section').hidden = mode !== 'camera';
  document.getElementById('viewer_section').hidden = mode === 'camera';
  let stopped = false, refreshTimer;
  function stop() {
    stopped = true; clearTimeout(refreshTimer);
    const controller = window.CarrierLive?.controller;
    controller?.stop('', false); controller?.unwatch('');
  }
  window.addEventListener('message', e => {
    if (e.origin === location.origin && e.source === parent && e.data === 'mycarrier-stop') stop();
  });
  window.addEventListener('pagehide', stop);
  document.getElementById('live_target').addEventListener('change',()=>{document.getElementById('live_notifications').replaceChildren();});
  async function refresh() {
    try {
      const demo = window.CarrierDemo, controller = window.CarrierLive?.controller;
      await demo.ready;
      if (stopped) return;
      if (!(demo.auth.authenticated || demo.auth.auth_required === false)) await demo.refreshAuth();
      if (stopped) return;
      if (!(demo.auth.authenticated || demo.auth.auth_required === false)) throw new Error('접속이 만료됐어요.');
      document.getElementById('camera_start').disabled = controller.active || controller.starting;
      controller.setCarriers(await demo.request('/carriers'));
      if (mode !== 'camera') {
        const history = await demo.request('/notifications');
        if (stopped) return;
        // Reverse because the shared renderer prepends cards; its seen set
        // prevents duplicates between history refreshes and live WebSockets.
        for (const event of history.slice(0, 20).reverse()) {
          const target = document.getElementById('live_target').value;
          if (target && String(event.carrier_id) !== target) continue;
          const list=document.getElementById('live_notifications');
          if(list.querySelector('[data-event-id="'+event.event_id+'"]')) continue;
          const card=document.createElement('article');card.className='carrier';card.dataset.eventId=String(event.event_id);
          const status=document.createElement('span');status.className='pill';status.textContent=event.is_stale?'이전 등록 기준의 기록':'이전 발견 기록';
          const title=document.createElement('h3');title.textContent='캐리어 #'+event.carrier_id;
          const score=document.createElement('p');score.className='muted';score.textContent='코사인 유사도 '+Number(event.similarity).toFixed(4)+' · '+new Date(event.created_at).toLocaleTimeString('ko-KR');
          const hint=document.createElement('p');hint.className='hint';hint.textContent='같은 실물인지 직접 확인해주세요.';
          card.append(status,title,score,hint);list.prepend(card);while(list.children.length>20)list.lastElementChild.remove();
        }
        document.getElementById('history_empty').hidden = document.getElementById('live_notifications').children.length > 0;
      }
      document.getElementById('connection_error').hidden = true;
    } catch (_) {
      const error = document.getElementById('connection_error'); error.hidden=false;
      error.textContent='연결을 확인하고 있어요. 접속이 만료됐다면 확인으로 돌아가 다시 로그인해주세요.';
    } finally { if (!stopped) refreshTimer=setTimeout(refresh, 5000); }
  }
  // live-camera.js owns visibility handling, including permission prompts.
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', refresh, {once:true}); else refresh();
})();
