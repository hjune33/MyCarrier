/* The server remains authoritative for orientation, SHA and crop validation. */
(() => {
  'use strict';
  const clamp=(n,lo,hi)=>Math.min(hi,Math.max(lo,n));
  function normalizeBox(box,width,height) {
    if(!Array.isArray(box)||box.length!==4||!box.every(Number.isFinite)||!Number.isFinite(width)||!Number.isFinite(height)||width<=0||height<=0)return null;
    const x1=clamp(Math.min(box[0],box[2]),0,width),y1=clamp(Math.min(box[1],box[3]),0,height);
    const x2=clamp(Math.max(box[0],box[2]),0,width),y2=clamp(Math.max(box[1],box[3]),0,height);
    return x2-x1>=1&&y2-y1>=1?[x1,y1,x2,y2]:null;
  }
  function moveBox(box,dx,dy,width,height) {
    const valid=normalizeBox(box,width,height);if(!valid)return null;
    const w=valid[2]-valid[0],h=valid[3]-valid[1],x=clamp(valid[0]+dx,0,width-w),y=clamp(valid[1]+dy,0,height-h);
    return [x,y,x+w,y+h];
  }
  function pointToImage(x,y,rect,width,height) {
    if(!rect||rect.width<=0||rect.height<=0)return null;
    return [clamp((x-rect.left)/rect.width*width,0,width),clamp((y-rect.top)/rect.height*height,0,height)];
  }
  function fitCanvas(width,height,limit=1024) {
    const s=Math.min(1,limit/Math.max(width,height));return [Math.max(1,Math.round(width*s)),Math.max(1,Math.round(height*s))];
  }
  const exports={normalizeBox,moveBox,pointToImage,fitCanvas};
  if(typeof module==='object'&&module.exports)module.exports=exports;
  if(typeof document==='undefined')return;
  function element(tag,text,className){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(className)n.className=className;return n;}
  class ROIEditor {
    constructor(container,onchange=()=>{}) {
      this.container=container;this.onchange=onchange;this.generation=0;this.busy=false;this.confirmed=false;this.box=null;
      this.message=element('p','사진을 고르면 캐리어 영역을 확인할 수 있어요.','hint');
      this.canvas=element('canvas',undefined,'roi-canvas');this.canvas.tabIndex=0;this.canvas.setAttribute('role','application');
      this.canvas.setAttribute('aria-label','캐리어 영역 편집. 드래그로 영역 지정, 내부 드래그로 이동, 모서리로 크기 조절. 방향키 이동, Shift 방향키 크기 조절, Enter 확인.');
      this.canvas.hidden=true;this.candidates=element('select');this.candidates.setAttribute('aria-label','탐지된 캐리어 선택');this.candidates.hidden=true;
      this.crop=element('canvas',undefined,'roi-crop-preview');this.crop.width=this.crop.height=256;this.crop.hidden=true;this.crop.setAttribute('aria-label','선택 영역 미리보기');
      const actions=element('div',undefined,'roi-actions');this.clear=element('button','다시 그리기','secondary');this.clear.type='button';
      this.confirm=element('button','영역 확인');this.confirm.type='button';this.confirm.disabled=true;actions.append(this.clear,this.confirm);
      this.container.replaceChildren(this.message,this.candidates,this.canvas,this.crop,actions);
      this.candidates.addEventListener('change',()=>{const c=this.payload?.candidates?.[Number(this.candidates.value)];this.box=c?normalizeBox(c.box,this.width,this.height):null;this.changed();});
      this.clear.addEventListener('click',()=>{this.box=null;this.candidates.value='';this.changed();this.canvas.focus();});
      this.confirm.addEventListener('click',()=>this.confirmSelection());
      this.canvas.addEventListener('pointerdown',e=>this.pointerDown(e));
      this.canvas.addEventListener('pointermove',e=>this.pointerMove(e));
      const end=()=>{this.drag=null;};this.canvas.addEventListener('pointerup',end);this.canvas.addEventListener('pointercancel',end);
      this.canvas.addEventListener('keydown',e=>this.key(e));
    }
    spec(){return !this.busy&&this.confirmed&&this.box?{source_sha256:this.payload.source_sha256,box:[...this.box]}:null;}
    invalidate(){++this.generation;this.controller?.abort();this.box=null;this.payload=null;this.image=null;this.confirmed=false;this.busy=false;this.canvas.hidden=this.crop.hidden=this.candidates.hidden=true;this.confirm.disabled=true;this.onchange();}
    async load(file) {
      this.invalidate();if(!file){this.message.textContent='사진을 선택해주세요.';return;}
      const generation=this.generation;this.busy=true;this.confirmed=false;this.message.textContent='캐리어 영역을 찾는 중…';this.onchange();
      this.controller=new AbortController();
      try {
        const body=new FormData();body.append('file',file);
        const payload=await window.CarrierDemo.request('/roi/proposals',{method:'POST',body,signal:this.controller.signal});
        if(generation!==this.generation)return;
        if(!/^[0-9a-f]{64}$/.test(payload.source_sha256)||!Number.isFinite(payload.width)||!Number.isFinite(payload.height)||payload.width<1||payload.height<1||!/^data:image\/jpeg;base64,/.test(payload.preview||''))throw new Error('영역 미리보기를 확인하지 못했어요. 사진을 다시 선택해주세요.');
        const image=new Image();image.src=payload.preview;await image.decode();if(generation!==this.generation)return;
        this.payload=payload;this.width=payload.width;this.height=payload.height;this.image=image;[this.canvas.width,this.canvas.height]=fitCanvas(this.width,this.height);
        this.canvas.hidden=false;this.candidates.replaceChildren();const empty=element('option','직접 영역 그리기');empty.value='';this.candidates.append(empty);
        const candidates=(payload.candidates||[]).filter(c=>normalizeBox(c.box,this.width,this.height));this.payload.candidates=candidates;
        candidates.forEach((c,i)=>{const o=element('option','캐리어 후보 '+(i+1));o.value=String(i);this.candidates.append(o);});
        this.candidates.hidden=candidates.length===0;
        if(candidates.length===1){this.candidates.value='0';this.box=normalizeBox(candidates[0].box,this.width,this.height);}
        else this.box=null;
        this.message.textContent=candidates.length?'캐리어 전체가 들어오도록 영역을 조절한 뒤 확인해주세요.':'자동 탐지된 캐리어가 없어요. 사진 위에서 캐리어 영역을 직접 그려주세요.';
        this.busy=false;this.changed();
      }catch(error){if(generation!==this.generation)return;this.busy=false;if(error.name!=='AbortError')this.message.textContent=error.message||'영역을 불러오지 못했어요.';this.onchange();}
    }
    changed() {this.confirmed=false;this.confirm.disabled=this.busy||!this.box;this.crop.hidden=!this.box;this.confirm.textContent='영역 확인';this.draw();this.onchange();}
    confirmSelection(){if(this.busy||!this.box)return;this.confirmed=true;this.confirm.textContent='영역 확인 완료';this.message.textContent='확인한 영역으로 비교해요. 영역을 바꾸면 다시 확인해주세요.';this.onchange();}
    draw() {
      if(!this.image)return;const c=this.canvas.getContext('2d');c.clearRect(0,0,this.canvas.width,this.canvas.height);c.drawImage(this.image,0,0,this.canvas.width,this.canvas.height);
      if(!this.box)return;const [x1,y1,x2,y2]=this.box,sx=this.canvas.width/this.width,sy=this.canvas.height/this.height;
      c.strokeStyle='#63deb0';c.lineWidth=3;c.strokeRect(x1*sx,y1*sy,(x2-x1)*sx,(y2-y1)*sy);c.fillStyle='#63deb0';
      for(const [x,y] of [[x1,y1],[x2,y1],[x1,y2],[x2,y2]])c.fillRect(x*sx-5,y*sy-5,10,10);
      const crop=this.crop.getContext('2d'),padX=(x2-x1)*.05,padY=(y2-y1)*.05;
      const bounds=[Math.max(0,x1-padX),Math.max(0,y1-padY),Math.min(this.width,x2+padX),Math.min(this.height,y2+padY)];
      const w=bounds[2]-bounds[0],h=bounds[3]-bounds[1],scale=224/Math.max(w,h),dw=Math.max(1,Math.round(w*scale)),dh=Math.max(1,Math.round(h*scale));
      crop.fillStyle='white';crop.fillRect(0,0,256,256);crop.drawImage(this.image,bounds[0]/this.width*this.image.width,bounds[1]/this.height*this.image.height,w/this.width*this.image.width,h/this.height*this.image.height,Math.floor((256-dw)/2),Math.floor((256-dh)/2),dw,dh);
    }
    point(e){return pointToImage(e.clientX,e.clientY,this.canvas.getBoundingClientRect(),this.width,this.height);}
    pointerDown(e) {
      if(!this.image||this.busy||e.button!==0)return;e.preventDefault();this.canvas.focus();this.canvas.setPointerCapture(e.pointerId);
      const p=this.point(e),b=this.box,rect=this.canvas.getBoundingClientRect();let mode='draw',corner=-1;
      if(b){const corners=[[b[0],b[1]],[b[2],b[1]],[b[0],b[3]],[b[2],b[3]]];corner=corners.findIndex(c=>Math.abs(c[0]-p[0])*rect.width/this.width<18&&Math.abs(c[1]-p[1])*rect.height/this.height<18);
        if(corner>=0)mode='resize';else if(p[0]>=b[0]&&p[0]<=b[2]&&p[1]>=b[1]&&p[1]<=b[3])mode='move';}
      this.drag={point:p,box:b?[...b]:null,mode,corner};if(mode==='draw')this.box=null;this.changed();
    }
    pointerMove(e) {
      if(!this.drag)return;e.preventDefault();const p=this.point(e),d=this.drag;
      if(d.mode==='move')this.box=moveBox(d.box,p[0]-d.point[0],p[1]-d.point[1],this.width,this.height);
      else if(d.mode==='draw')this.box=normalizeBox([...d.point,...p],this.width,this.height);
      else {const b=[...d.box];b[d.corner%2?2:0]=p[0];b[d.corner>=2?3:1]=p[1];this.box=normalizeBox(b,this.width,this.height);}
      this.changed();
    }
    key(e) {
      if(e.key==='Enter'){e.preventDefault();this.confirmSelection();return;}if(e.key==='Escape'){this.box=null;this.changed();return;}
      if(!this.box||!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))return;e.preventDefault();
      const step=Math.max(1,Math.round(Math.max(this.width,this.height)/200)),dx=(e.key==='ArrowRight'?step:e.key==='ArrowLeft'?-step:0),dy=(e.key==='ArrowDown'?step:e.key==='ArrowUp'?-step:0);
      this.box=e.shiftKey?normalizeBox([this.box[0],this.box[1],this.box[2]+dx,this.box[3]+dy],this.width,this.height):moveBox(this.box,dx,dy,this.width,this.height);this.changed();
    }
  }
  window.CarrierROI={...exports,ROIEditor};
})();
