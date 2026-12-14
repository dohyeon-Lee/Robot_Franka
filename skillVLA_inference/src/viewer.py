"""Read-only localhost camera viewer. JPEG work stays off the control thread."""
from collections import deque
from datetime import datetime
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import shutil
import subprocess
import threading
import time
from urllib.parse import urlparse
import webbrowser
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from trajectory import project_plan
from reference_demo import ReferenceDemo


def uv_to_pixel(uv,width,height):
    """Same orientation as LIBERO goal_overlay.marks_from_uv; never mirror."""
    value=np.asarray(uv,dtype=float)
    if value.shape!=(2,) or not np.isfinite(value).all() or np.any(np.abs(value)>1.0001):
        return None
    point=(np.clip(value,-1,1)+1)*np.array([width-1,height-1])/2
    return tuple(int(round(x)) for x in point)


def _render_bgr(rgb,uv,max_width,trajectory_pixels=None):
    h,w=rgb.shape[:2]
    if w>max_width:
        rgb=cv2.resize(rgb,(max_width,max(1,round(h*max_width/w))),interpolation=cv2.INTER_AREA)
    image=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    if trajectory_pixels is not None:
        pixels=np.asarray(trajectory_pixels)*np.array([(image.shape[1]-1)/max(1,w-1),(image.shape[0]-1)/max(1,h-1)])
        segments=[]
        for first,second in zip(pixels[:-1],pixels[1:]):
            if not np.isfinite([first,second]).all() or np.max(np.abs([first,second]))>1e7:continue
            visible,a,b=cv2.clipLine((0,0,image.shape[1],image.shape[0]),
                tuple(np.rint(first).astype(int)),tuple(np.rint(second).astype(int)))
            if visible:
                segments.append((a,b))
        for color,width in (((0,0,0),6),((240,220,40),3)):
            for a,b in segments:cv2.line(image,a,b,color,width,cv2.LINE_AA)
        for point,color in ((pixels[0],(255,255,255)),(pixels[-1],(230,80,255))):
            if np.isfinite(point).all() and 0<=point[0]<image.shape[1] and 0<=point[1]<image.shape[0]:
                cv2.circle(image,tuple(np.rint(point).astype(int)),6,(0,0,0),-1,cv2.LINE_AA)
                cv2.circle(image,tuple(np.rint(point).astype(int)),4,color,-1,cv2.LINE_AA)
    point=uv_to_pixel(uv,image.shape[1],image.shape[0]) if uv is not None else None
    if point is not None:
        cv2.circle(image,point,12,(0,0,0),5,cv2.LINE_AA)
        cv2.circle(image,point,11,(110,255,40),2,cv2.LINE_AA)
        cv2.drawMarker(image,point,(110,255,40),cv2.MARKER_CROSS,30,2,cv2.LINE_AA)
    return image


def render_rgb(rgb,uv,max_width,trajectory_pixels=None):
    return cv2.cvtColor(_render_bgr(rgb,uv,max_width,trajectory_pixels),cv2.COLOR_BGR2RGB)


def render_frame(rgb,uv,max_width,trajectory_pixels=None):
    image=_render_bgr(rgb,uv,max_width,trajectory_pixels)
    ok,data=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,80])
    return data.tobytes() if ok else None


class Viewer:
    def __init__(self,provider,cfg,skill_cfg):
        self.provider=provider;self.cfg=cfg;self.skill_cfg=skill_cfg
        self.lock=threading.Lock();self.stopped=threading.Event()
        self.status=None;self.events=deque(maxlen=30);self.updated=None;self.changed=None
        self.trajectory=None;self.trajectory_note='full-skill 예측 대기';self.projection_note=''
        self.frames={};self.live={};self.seen={};self.received={};self.last_key=None
        self.reference=None;self.reference_info={'available':False}
        reference=cfg.get('reference_demo',{})
        if reference.get('enabled',False):
            try:
                self.reference=ReferenceDemo(cfg.get('reference_directory',''),reference.get('alpha',.5))
                self.reference_info=self.reference.info
            except Exception as exc:self.reference_info={'available':False,'error':str(exc)}
        viewer=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                route=urlparse(self.path).path
                if route=='/':data=HTML.encode();kind='text/html; charset=utf-8'
                elif route=='/reference.json':data=json.dumps(viewer.reference_info).encode();kind='application/json'
                elif route in ('/reference/external.png','/reference/wrist.png'):
                    if viewer.reference is None:self.send_error(404);return
                    viewer.reference.serve(self,route.split('/')[-1].split('.')[0]);return
                elif route=='/state':data=json.dumps(viewer.snapshot()).encode();kind='application/json'
                elif route in ('/external.jpg','/wrist.jpg'):
                    with viewer.lock:data=viewer.frames.get(route[1:-4])
                    kind='image/jpeg'
                    if data is None:self.send_error(503,'Camera not ready');return
                else:self.send_error(404);return
                try:
                    self.send_response(200);self.send_header('Content-Type',kind)
                    self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)))
                    self.end_headers();self.wfile.write(data)
                except (BrokenPipeError,ConnectionResetError):pass
        try:self.server=ThreadingHTTPServer(('127.0.0.1',cfg.get('port',8017)),Handler)
        except OSError as exc:
            if exc.errno!=98:raise
            self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.server.daemon_threads=True
        self.url='http://127.0.0.1:%d/'%self.server.server_address[1]
        self.http_thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.image_thread=threading.Thread(target=self._images,daemon=True)
        self.http_thread.start();self.image_thread.start()
        print('SkillVLA 카메라/UV 화면: '+self.url,flush=True)
        if cfg.get('open_browser',True):threading.Thread(target=self._open,daemon=True).start()

    def _open(self):
        if self.cfg.get('fullscreen',True):
            for browser in ('google-chrome','chromium','chromium-browser'):
                exe=shutil.which(browser)
                if exe:
                    subprocess.Popen([exe,'--new-window','--start-fullscreen',self.url],
                                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                    return
        webbrowser.open_new_tab(self.url)

    def reset(self):
        with self.lock:
            self.status=None;self.updated=None;self.changed=None;self.events.clear();self.last_key=None
            self.trajectory=None;self.projection_note=''

    def prediction(self,status,*,rollout,step,infer_ms,trajectory=None,trajectory_note=''):
        now=time.monotonic();status=dict(status)
        with self.lock:
            key=(rollout,status.get('skill_index'))
            if key!=self.last_key:
                event={'rollout':rollout,'step':step,'skill_index':status.get('skill_index'),
                       'code':status.get('code'),'uv':status.get('uv'),
                       'time':datetime.now(ZoneInfo('Asia/Seoul')).strftime('%H:%M:%S'),
                       'kind':'start' if self.last_key is None else 'transition'}
                self.events.appendleft(event);self.changed=now;self.last_key=key
            self.status={**status,'prediction_step':step,'rollout':rollout,'infer_ms':infer_ms}
            self.trajectory=trajectory;self.trajectory_note=trajectory_note
            self.updated=now

    def snapshot(self):
        now=time.monotonic()
        with self.lock:
            return {'prediction':self.status,'events':list(self.events),'live':dict(self.live),
                'prediction_age_s':None if self.updated is None else now-self.updated,
                'camera_age_s':{k:now-t for k,t in self.received.items()},
                'transition_age_s':None if self.changed is None else now-self.changed,
                'trajectory_status':self.projection_note or self.trajectory_note,
                'end_threshold':self.skill_cfg['end_threshold'],
                'min_skill_steps':self.skill_cfg['min_skill_steps']}

    def _images(self):
        period=1./max(1,min(20,float(self.cfg.get('fps',10))))
        while not self.stopped.is_set():
            started=time.monotonic()
            try:
                frames,live=self.provider()
                calibration=live.pop('external_calibration',None)
                with self.lock:
                    self.live=live
                    uv=None if self.status is None else self.status.get('display_uv',self.status.get('uv'))
                    plan=self.trajectory
                for key,rgb in frames.items():
                    if rgb is None:continue
                    # ROS callbacks replace arrays, rather than mutating them.
                    if self.seen.get(key) is not rgb:
                        self.seen[key]=rgb
                        with self.lock:self.received[key]=started
                    pixels=None
                    if key=='external' and self.cfg.get('full_skill_trajectory',True):
                        pixels,note=project_plan(plan,calibration,[rgb.shape[1],rgb.shape[0]])
                        with self.lock:self.projection_note=note if plan is not None else self.trajectory_note or note
                    data=render_frame(rgb,uv if key=='external' else None,int(self.cfg.get('max_width',960)),pixels)
                    with self.lock:
                        if data is not None:self.frames[key]=data
            except Exception as exc:
                with self.lock:self.live={'error':str(exc)}
            self.stopped.wait(max(.001,period-(time.monotonic()-started)))

    def close(self):
        self.stopped.set();self.server.shutdown();self.server.server_close()
        self.image_thread.join(timeout=1);self.http_thread.join(timeout=1)


HTML=r'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SkillVLA · 카메라와 Predictor UV</title><style>
*{box-sizing:border-box}body{margin:0;background:#101722;color:#eaf0f7;font:16px system-ui,"Noto Sans CJK KR",sans-serif}
header{padding:20px 26px;display:flex;align-items:center;gap:18px;border-bottom:1px solid #314054}h1{font-size:24px;margin:0}
button{background:#28384e;border:1px solid #526982;color:#fff;border-radius:8px;padding:10px 15px;cursor:pointer}header button{margin-left:auto}
main{max-width:2000px;margin:auto;padding:20px 26px}.muted{color:#aab9cc;font-size:14px}#phase{padding:6px 12px;border-radius:20px;background:#293b51}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:16px}.metric,.view,.history{background:#192434;border:1px solid #35455b;border-radius:12px;padding:16px}
.value{font-size:27px;font-weight:650;margin-top:7px}.views{display:grid;grid-template-columns:1fr 1fr;gap:16px}.view{padding:12px;overflow:hidden}.caption{display:flex;justify-content:space-between;margin:0 3px 10px}.image{width:100%;aspect-ratio:16/9;background:#080d14;position:relative;display:grid;place-items:center;border-radius:6px;overflow:hidden}.image img{width:100%;height:100%;object-fit:contain;position:absolute}.placeholder{color:#8c9bb0}
#banner{min-height:38px;padding:8px 12px;margin-bottom:12px;border-radius:8px;background:#223048;color:#aebdd0}#banner.flash{background:#254d36;color:#baffbc;outline:1px solid #61d681}
.history{margin-top:16px}h2{font-size:17px;margin:0 0 10px}table{width:100%;border-collapse:collapse;text-align:left}td,th{padding:8px;border-bottom:1px solid #304055;font-size:14px}th{color:#9cb0c8;font-weight:500}#bar{height:5px;background:#344259;border-radius:4px;margin-top:9px;overflow:hidden}#fill{height:100%;background:#58d5b8;width:0}.warning{color:#ffc07b}
@media(max-width:850px){.views{grid-template-columns:1fr}.metrics{grid-template-columns:1fr 1fr}header{flex-wrap:wrap}}
</style><header><h1>SkillVLA <span class="muted">Predictor UV · 실시간 관측</span></h1><span id="phase">연결 중</span><button id="fullscreen">전체 화면</button></header>
<main><div class="metrics"><section class="metric"><div class="muted">현재 스킬 · FSQ 코드</div><div id="skill" class="value">—</div></section>
<section class="metric"><div class="muted">Predictor 목표 UV · 정규화 좌표</div><div id="uv" class="value">—</div></section>
<section class="metric"><div class="muted">종료 확률 · 임계값 <span id="threshold">—</span></div><div id="prob" class="value">—</div><div id="bar"><div id="fill"></div></div></section>
<section class="metric"><div class="muted">Rollout · 실행 step · 모델 시간</div><div id="step" class="value">—</div><div id="timing" class="muted">예측 대기</div></section></div>
<div id="banner">추론을 시작하면 Predictor의 스킬·목표 UV가 표시됩니다.</div>
<div class="views"><section class="view"><div class="caption"><b>외부 카메라</b><span id="extAge" class="muted">연결 대기</span></div><div class="image"><span class="placeholder">외부 카메라 수신 대기</span><img id="external" alt="" hidden></div><p class="muted">초록 십자: Predictor 목표 UV · 청록 선: VSA full-skill 예측 · 흰 점: 시작 · 분홍 점: 끝</p><p class="muted" id="trajectory">full-skill 예측 대기</p></section>
<section class="view"><div class="caption"><b>손목 카메라</b><span id="wristAge" class="muted">연결 대기</span></div><div class="image"><span class="placeholder">손목 카메라 수신 대기</span><img id="wrist" alt="" hidden></div><p class="muted">UV는 외부 카메라 기준이므로 손목 영상에는 표시하지 않습니다.</p></section></div>
<section id="referenceSection" class="history" hidden><h2 id="referenceTitle">학습 데모와 겹쳐 보기</h2>
<div style="display:flex;gap:18px;flex-wrap:wrap;align-items:center;margin-bottom:14px">
<label>데모 겹침 비율 <input id="referenceAlpha" type="range" min="0" max="100" value="50"><span id="referenceAlphaValue">50%</span></label></div>
<div class="views"><section class="view"><div class="caption"><b>외부 · 실시간 + 학습 데모</b></div><canvas id="compareExternal" style="width:100%;aspect-ratio:16/9;background:#080d14"></canvas></section>
<section class="view"><div class="caption"><b>손목 · 실시간 + 학습 데모</b></div><canvas id="compareWrist" style="width:100%;aspect-ratio:16/9;background:#080d14"></canvas></section></div>
<p class="muted">학습 ep18의 첫 프레임을 고정해서 겹칩니다. 0%는 실시간, 100%는 데모입니다. 카메라 영상을 자동 정렬하거나 뒤집지 않습니다.</p></section>
<section class="history"><h2>스킬 시작·전환 이력 <span class="muted">동일 코드가 다시 선택돼도 새 스킬로 표시</span></h2><table><thead><tr><th>시각</th><th>시점</th><th>스킬 순서</th><th>코드</th><th>목표 UV</th></tr></thead><tbody id="events"></tbody></table></section>
<p class="muted">관측 전용 화면입니다. 시작·중단은 기존처럼 터미널 Enter, 전체 종료는 Ctrl+C입니다. 창을 닫아도 평가는 계속됩니다. UV는 스킬 목표 예측이며, 청록 선은 VSA 보조 예측으로 실제 로봇 명령 궤적과 다를 수 있습니다.</p></main>
<script>
const $=id=>document.getElementById(id),fmt=x=>Number(x).toFixed(3);let alive=true;
$('fullscreen').onclick=()=>{if(document.fullscreenElement)document.exitFullscreen();else document.documentElement.requestFullscreen()};
function age(id,v){$(id).textContent=v==null?'수신 대기':(v>1?'영상 지연 ':'수신 ')+v.toFixed(1)+'초 전';$(id).className=v>1?'warning':'muted'}
function uvtext(uv){return Array.isArray(uv)&&uv.length===2?uv.map(fmt).join(', '):'—'}
async function state(){try{const r=await fetch('/state',{cache:'no-store'});if(!r.ok)throw Error(r.status);const s=await r.json(),p=s.prediction,l=s.live;
$('phase').textContent=l.error?'화면 오류':l.running?'추론 실행 중':p?'중단 · 마지막 예측 표시':'카메라 관측 · 추론 대기';
$('threshold').textContent=s.end_threshold.toFixed(2);age('extAge',s.camera_age_s.external);age('wristAge',s.camera_age_s.wrist);
$('trajectory').textContent=s.trajectory_status||'full-skill 표시 꺼짐';
$('skill').textContent=p?'#'+(p.skill_index+1)+' · '+p.code:'—';$('uv').textContent=p?uvtext(p.uv):'—';
let v=p?.termination_probability;$('prob').textContent=v==null?'—':v.toFixed(3);$('fill').style.width=(v==null?0:Math.max(0,Math.min(1,v))*100)+'%';
$('step').textContent=l.running||p?'R'+(l.rollout??p?.rollout??0)+' · '+(l.step??0)+' / '+(l.max_steps??'—'):'—';
$('timing').textContent=p?(p.infer_ms.toFixed(0)+' ms · 결과 '+s.prediction_age_s.toFixed(1)+'초 전'):'예측 대기';
const e=s.events[0],flash=l.running&&s.transition_age_s!=null&&s.transition_age_s<3;
$('banner').className=flash?'flash':'';$('banner').textContent=l.error||(!p?'추론을 시작하면 Predictor의 스킬·목표 UV가 표시됩니다.':flash?((e.kind==='start'?'스킬 시작':'스킬 전환')+' · step '+e.step+' → #'+(e.skill_index+1)+' / 코드 '+e.code):'현재 스킬 #'+(p.skill_index+1)+' · 목표 UV 유지 중');
$('events').replaceChildren(...s.events.map(e=>{const tr=document.createElement('tr');for(const text of [e.time,(e.kind==='start'?'시작':'전환')+' · step '+e.step,'#'+(e.skill_index+1),e.code,uvtext(e.uv)]){const td=document.createElement('td');td.textContent=text;tr.append(td)}return tr}));
}catch(e){$('phase').textContent='평가 연결 종료';$('banner').textContent='실행이 종료됐거나 화면 연결이 끊겼습니다. 이전 영상이 표시될 수 있습니다.'}if(alive)setTimeout(state,200)}
async function image(id){try{const r=await fetch('/'+id+'.jpg',{cache:'no-store'});if(r.ok){const blob=await r.blob(),url=URL.createObjectURL(blob),img=$(id);await new Promise(resolve=>{img.onload=resolve;img.onerror=resolve;img.src=url});img.hidden=false;URL.revokeObjectURL(url)}}catch(e){}if(alive)setTimeout(()=>image(id),100)}
async function referenceDemo(){
try{const r=await fetch('/reference.json'),m=await r.json();if(!m.available)return;
const ext=new Image(),wrist=new Image(),alpha=$('referenceAlpha');
$('referenceSection').hidden=false;$('referenceTitle').textContent='학습 데모 ep'+m.episode_index+' · 첫 프레임 고정';
alpha.value=Math.round(m.alpha*100);$('referenceAlphaValue').textContent=alpha.value+'%';
await Promise.all([[ext,'external'],[wrist,'wrist']].map(([img,key])=>new Promise((resolve,reject)=>{img.onload=resolve;img.onerror=reject;img.src='/reference/'+key+'.png'})));
alpha.oninput=()=>{$('referenceAlphaValue').textContent=alpha.value+'%'};
const draw=()=>{if(!alive)return;
for(const [live,reference,id] of [[$('external'),ext,'compareExternal'],[$('wrist'),wrist,'compareWrist']]){
const canvas=$(id),width=reference.naturalWidth||320,height=reference.naturalHeight||180;if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height}
const ctx=canvas.getContext('2d');ctx.globalAlpha=1;ctx.fillStyle='#080d14';ctx.fillRect(0,0,width,height);
if(live.naturalWidth)ctx.drawImage(live,0,0,width,height);
ctx.globalAlpha=live.naturalWidth?Number(alpha.value)/100:1;ctx.drawImage(reference,0,0,width,height);ctx.globalAlpha=1}
setTimeout(draw,100)};draw();
}catch(e){console.warn('Reference demo unavailable',e)}}
window.addEventListener('pagehide',()=>alive=false);state();image('external');image('wrist');referenceDemo();
</script></html>'''
