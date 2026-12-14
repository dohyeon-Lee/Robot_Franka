"""Camera and collection status window."""
import argparse
from collections import OrderedDict
import io
import json
import math
from pathlib import Path
import re
import time

import yaml




def format_duration(seconds):
    hours,remainder=divmod(max(0,int(seconds)),3600)
    minutes,seconds=divmod(remainder,60)
    return '%02d:%02d:%02d'%(hours,minutes,seconds)


class Progress:
    """Display only facts emitted by the unchanged collector, never fake %s."""
    def __init__(self, existing_episodes=0, existing_success=0, existing_failure=0,
                 existing_success_duration_s=0., fps=15.):
        self.existing = existing_episodes
        self.existing_success=existing_success
        self.existing_failure=existing_failure
        self.existing_success_duration_s=existing_success_duration_s
        self.fps=float(fps)
        self.saved = {}
        self.pending = {}
        self.episode = None
        self.recording = self.saving = self.finalizing = self.finalized = False
        self.frames = 0
        self.started = None
        self.note = '연결을 준비하고 있습니다.'
        self.error = ''

    @property
    def total(self):
        return self.existing+len(self.saved)

    @property
    def successes(self):
        return self.existing_success+sum(entry['success'] for entry in self.saved.values())

    @property
    def failures(self):
        return self.existing_failure+sum(not entry['success'] for entry in self.saved.values())

    @property
    def success_duration_s(self):
        return self.existing_success_duration_s+sum(
            entry['frames']/self.fps for entry in self.saved.values() if entry['success'])

    def feed(self, line):
        line = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', line)
        match = re.search(r'Recording episode (\d+)\.\.\.', line)
        if match:
            self.episode = int(match[1]);self.recording = True;self.saving = bool(self.pending)
            self.started = time.monotonic();self.note = '녹화 중 · 초록/실패 버튼으로 종료하면 HOME으로 복귀합니다.';self.error = ''
        match = re.search(r'Episode (\d+) finished \((success|failure), (\d+) steps\)\. Saving', line)
        if match:
            self.episode = int(match[1]);self.frames = int(match[3])
            self.pending[int(match[1])]={'success':match[2]=='success','frames':int(match[3])}
            self.recording = False;self.saving = True;self.note = '백그라운드 저장 중 · record 버튼으로 다음 추종·녹화를 시작할 수 있습니다.'
        match = re.search(r'Saved (success|failure) LeRobot episode (\d+) \((\d+) steps\)', line)
        if match:
            if int(match[2])>=self.existing:
                self.saved[int(match[2])] = {'success':match[1]=='success','frames':int(match[3])}
            self.pending.pop(int(match[2]),None)
            self.saving = bool(self.pending)
            if not self.recording:
                self.frames = int(match[3])
                self.note = '백그라운드 저장 중 · 다음 녹화 가능' if self.saving else '저장 완료 · 다음 녹화를 시작할 수 있습니다.'
            self.error = ''
        if 'Finalizing LeRobot dataset' in line:
            self.recording = self.saving = False;self.finalizing = True;self.note = '데이터셋을 마무리하고 있습니다.'
        if 'Dataset finalized.' in line:
            self.finalizing = False;self.finalized = True;self.note = '데이터셋 마무리 완료'
        if 'Upload dataset ' in line:
            self.note = '터미널에서 업로드 여부를 선택하세요. UI 종료는 로컬 저장만 합니다.'
        if 'Failed to save episode' in line or 'Recording not started:' in line:
            self.error = line.strip()
            failed=re.search(r'Failed to save episode (\d+):',line)
            if failed:self.pending.pop(int(failed[1]),None)
            self.saving = bool(self.pending)
        if 'discarding' in line and 'unsaved steps' in line:
            self.recording = False;self.error = '녹화 중 종료되어 미저장 프레임이 폐기됐습니다.'
        if 'discarded after tail trim:' in line:
            self.recording=False
            self.note='마지막 구간 제외 후 남는 프레임이 없어 짧은 데모를 저장하지 않았습니다.'


class Tail:
    def __init__(self, path):
        self.path = Path(path);self.offset = 0;self.pending = ''

    def lines(self):
        if not self.path.is_file():
            return []
        with self.path.open(errors='replace') as stream:
            stream.seek(self.offset)
            text = self.pending+stream.read()
            self.offset = stream.tell()
        chunks = text.split('\n');self.pending = chunks.pop()
        # input() prompts are not newline terminated.
        if 'Upload dataset ' in self.pending and '[y/N]' in self.pending:
            chunks.append(self.pending);self.pending = ''
        return chunks


class Window:
    def __init__(self, session, preview=False):
        import tkinter as tk
        from tkinter import ttk
        from PIL import Image, ImageTk
        self.tk,self.ttk,self.Image,self.ImageTk = tk,ttk,Image,ImageTk
        self.session = Path(session);self.preview = preview
        self.cfg = yaml.safe_load((self.session/'config.yaml').read_text())
        params = self.cfg['collector'];self.dataset = Path(params['dataset_root'])/params['dataset_name']
        info = self.dataset/'lerobot/meta/info.json'
        existing = json.loads(info.read_text()).get('total_episodes',0) if info.is_file() else 0
        history_path=self.session/'dataset_totals.json'
        history=json.loads(history_path.read_text()) if history_path.is_file() else {}
        self.progress = Progress(history.get('total',existing),history.get('success',0),history.get('failure',0),
                                 history.get('success_duration_s',0.),fps=params['fps'])
        self.tail = Tail(self.session/'collector.log')
        self.images = {};self.photos = {};self.received = {};self.rendered = {}
        self.image_stamps={};self.packets=OrderedDict();self.overlay=None;self.overlay_captions={}
        overlay=self.cfg.get('ui',{}).get('eef_overlay',{})
        if overlay.get('enabled',False):
            from overlay import EefOverlay
            self.overlay=EefOverlay(overlay)
            (self.session/'ui_overlay.json').write_text(json.dumps(self.overlay.describe(),indent=2)+'\n')
        self.node = self.ros = None;self.exit_sent = False;self.close_scheduled = False
        self.pressed={};self.last_button='아직 버튼 입력이 없습니다.'
        from button_guard import ButtonGuard
        self.input_guard=ButtonGuard()
        self.root = tk.Tk();self.root.title(self.cfg.get('ui',{}).get('title','Dohyeon · 데모 수집'))
        self.root.geometry('1280x860');self.root.minsize(920,680)
        self.root.attributes('-fullscreen',True)
        self.root.bind('<Escape>',lambda event:self.root.attributes('-fullscreen',False))
        self.root.configure(bg='#f3f5f7')
        style = ttk.Style(self.root);style.theme_use('clam')
        style.configure('TFrame',background='#f3f5f7')
        style.configure('TLabel',background='#f3f5f7',foreground='#17212b',font=('Noto Sans CJK KR',11))
        style.configure('Title.TLabel',font=('Noto Sans CJK KR',20,'bold'))
        style.configure('Small.TLabel',font=('Noto Sans CJK KR',10),foreground='#607080')
        style.configure('Value.TLabel',font=('Noto Sans CJK KR',17,'bold'))
        style.configure('TButton',font=('Noto Sans CJK KR',12),padding=(18,12))
        style.configure('TRadiobutton',background='#f3f5f7',font=('Noto Sans CJK KR',11))
        body=ttk.Frame(self.root,padding=24);body.pack(fill='both',expand=True)
        top=ttk.Frame(body);top.pack(fill='x')
        ttk.Label(top,text='데모 수집',style='Title.TLabel').pack(side='left')
        self.phase=ttk.Label(top,text='연결 준비 중',style='Value.TLabel');self.phase.pack(side='right')
        trim=float(self.cfg.get('saving',{}).get('trim_tail_s',0.))
        caption=params['dataset_name']+'  ·  '+str(params['fps'])+' FPS'
        if trim:caption+='  ·  성공·실패 저장 시 마지막 %g초 제외'%trim
        ttk.Label(body,text=caption,style='Small.TLabel').pack(anchor='w',pady=(4,16))
        views=ttk.Frame(body);views.pack(fill='both',expand=True)
        self.panels={};self.camera_labels={}
        for i,(key,title) in enumerate([('wrist_left','손목 카메라'),('side_view_1_left','외부 카메라')]):
            views.columnconfigure(i,weight=1,uniform='camera')
            frame=ttk.Frame(views,padding=(0 if i==0 else 8,0,8 if i==0 else 0,0));frame.grid(row=0,column=i,sticky='nsew')
            ttk.Label(frame,text=title,font=('Noto Sans CJK KR',12,'bold')).pack(anchor='w',pady=(0,8))
            image=tk.Label(frame,text='카메라 연결 대기',bg='#17212b',fg='#dce4ec',
                           font=('Noto Sans CJK KR',13),width=1,height=1)
            image.pack(fill='both',expand=True);self.panels[key]=image
            label=ttk.Label(frame,text='수신 대기',style='Small.TLabel');label.pack(anchor='w',pady=6);self.camera_labels[key]=label
        views.rowconfigure(0,weight=1)
        cards=ttk.Frame(body);cards.pack(fill='x',pady=(20,12))
        self.values={}
        for title,key in [('추종','following'),('녹화 / 저장','recording'),('저장된 에피소드','saved'),('이번 실행','session')]:
            card=ttk.Frame(cards,padding=(0,0,32,0));card.pack(side='left',fill='x',expand=True)
            ttk.Label(card,text=title,style='Small.TLabel').pack(anchor='w')
            label=ttk.Label(card,text='—',style='Value.TLabel');label.pack(anchor='w');self.values[key]=label
            if key=='saved':
                self.outcome_counts=ttk.Label(card,text='성공 0개 · 실패 0개',style='Small.TLabel')
                self.outcome_counts.pack(anchor='w')
                self.success_duration=ttk.Label(card,text='성공 총 길이 00:00:00',style='Small.TLabel')
                self.success_duration.pack(anchor='w')
        alignment=ttk.Frame(body);alignment.pack(fill='x',pady=(0,12))
        self.alignment_caption=ttk.Label(alignment,text='관절 자세 비교 · 연결 대기',style='Small.TLabel')
        self.alignment_caption.pack(anchor='w',pady=(0,5))
        joint_row=ttk.Frame(alignment);joint_row.pack(fill='x')
        self.joint_badges=[]
        for i in range(7):
            joint_row.columnconfigure(i,weight=1,uniform='joint')
            badge=tk.Label(joint_row,text='J%d\n—'%(i+1),bg='#e2e8ee',fg='#607080',
                           font=('Noto Sans CJK KR',11,'bold'),padx=4,pady=4)
            badge.grid(row=0,column=i,sticky='ew',padx=(0,6 if i<6 else 0))
            self.joint_badges.append(badge)
        buttons=ttk.Frame(body);buttons.pack(fill='x',pady=(0,12));self.button_badges={}
        for key,text in [('record','RECORD · 추종'),('success','초록 · 성공 종료'),('failed','실패')]:
            badge=tk.Label(buttons,text=text,padx=14,pady=7,bg='#e2e8ee',fg='#405060',font=('Noto Sans CJK KR',11,'bold'))
            badge.pack(side='left',padx=(0,10));self.button_badges[key]=badge
        self.last_button_label=ttk.Label(buttons,text=self.last_button,style='Small.TLabel');self.last_button_label.pack(side='left',padx=8)
        self.control_value=ttk.Label(body,text='제어 연결 준비 중',style='Small.TLabel')
        self.control_value.pack(anchor='w',pady=(0,10))
        from connection_status import read_wrist_camera_outcome
        self.wrist_camera_outcome=tk.StringVar(value=read_wrist_camera_outcome(
            self.session,self.cfg.get('saving',{}).get('wrist_camera_error_outcome','failure')))
        outcomes=ttk.Frame(body);outcomes.pack(fill='x',pady=(0,10))
        ttk.Label(outcomes,text='손목캠 오류로 녹화 중단 시:',style='Small.TLabel').pack(side='left',padx=(0,12))
        for text,value in [('성공으로 저장','success'),('실패로 저장','failure')]:
            ttk.Radiobutton(outcomes,text=text,value=value,variable=self.wrist_camera_outcome,
                            command=self.set_wrist_camera_outcome).pack(side='left',padx=(0,16))
        self.bar=ttk.Progressbar(body,mode='indeterminate');self.bar.pack(fill='x',pady=(0,8));self.busy=False
        self.note=ttk.Label(body,text='',wraplength=1180);self.note.pack(anchor='w')
        self.error=ttk.Label(body,text='',foreground='#b42318',wraplength=1180);self.error.pack(anchor='w',pady=4)
        bottom=ttk.Frame(body);bottom.pack(fill='x',pady=(12,0))
        ttk.Label(bottom,text='record: 추종·녹화 시작 / 종료   ·   초록: 성공 종료   ·   실패: 실패 종료',style='Small.TLabel').pack(side='left')
        self.button=ttk.Button(bottom,text='수집 종료 · 로컬 저장',command=self.request_exit);self.button.pack(side='right')
        ttk.Label(body,text='Enter 종료도 그대로 사용합니다. 녹화 중 Enter는 미저장 데이터를 버립니다.',style='Small.TLabel').pack(anchor='w',pady=(8,0))
        ttk.Label(body,text='저장 위치  '+str(self.dataset),style='Small.TLabel',wraplength=1180).pack(anchor='w',pady=(4,0))
        self.root.protocol('WM_DELETE_WINDOW',self.request_exit)
        if not preview:
            self.start_ros()
        else:
            self.preview_frames()
        self.tick()

    def set_wrist_camera_outcome(self):
        from connection_status import write_wrist_camera_outcome
        try:write_wrist_camera_outcome(self.session,self.wrist_camera_outcome.get())
        except OSError as exc:self.error.configure(text='손목캠 오류 저장 결과 설정 실패: '+str(exc))

    def start_ros(self):
        import rclpy
        from rclpy.qos import QoSProfile,ReliabilityPolicy
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import Bool,Float64MultiArray,String
        self.ros=rclpy;rclpy.init(args=[])
        self.node=rclpy.create_node('dohyeon_collection_viewer')
        qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        base=yaml.safe_load(Path(self.cfg['pipeline']['collector_config']).read_text())['lerobot_dataset_collector']['ros__parameters']
        base.update(self.cfg['collector'])
        for topic in base['camera_topics']:
            key=topic.split('/camera/',1)[1].split('/',1)[0]
            def callback(msg,key=key):
                self.images[key]=bytes(msg.data);self.received[key]=time.monotonic()
                self.image_stamps[key]=msg.header.stamp.sec*1000000000+msg.header.stamp.nanosec
            self.node.create_subscription(CompressedImage,topic,callback,qos)
        for key in self.button_badges:
            def button(msg,key=key):
                for accepted,_ in self.input_guard.receive(key,msg.data):
                    self.show_button(accepted)
            self.node.create_subscription(Bool,'/gello/switch/'+key,button,10)
        self.node.create_subscription(Float64MultiArray,'/gello/joint_command',
                                      lambda msg:self.received.update(gello=time.monotonic()),qos)
        if self.overlay is not None:
            def metadata(msg):
                try:
                    packet=json.loads(msg.data);stamp=int(packet['stamp_ns'])
                    self.packets[stamp]=packet
                    while len(self.packets)>60:self.packets.popitem(last=False)
                except (ValueError,KeyError,TypeError):pass
            self.node.create_subscription(String,base['camera_metadata_topic'],metadata,10)

    def preview_frames(self):
        from PIL import ImageDraw
        for i,key in enumerate(self.panels):
            img=self.Image.new('RGB',(960,540),'#d9e2e8');draw=ImageDraw.Draw(img)
            for x in range(0,960,60):draw.line((x,0,x,540),fill='#cad5df')
            for y in range(0,540,60):draw.line((0,y,960,y),fill='#cad5df')
            draw.rectangle((220+i*100,160,470+i*100,390),fill='#52796f',outline='#263d36',width=4)
            draw.text((24,24),'PREVIEW / simulated camera',fill='#17212b')
            data=io.BytesIO();img.save(data,format='JPEG');self.images[key]=data.getvalue();self.received[key]=time.monotonic()

    def request_exit(self):
        state_path=self.session/'ui_state.json'
        state=json.loads(state_path.read_text()) if state_path.is_file() else {}
        if state.get('phase')=='error':
            self.root.destroy();return
        if self.progress.recording:
            self.progress.error='녹화 중입니다. 초록 또는 실패 버튼으로 에피소드를 저장한 뒤 종료하세요.'
            self.error.configure(text=self.progress.error)
            return
        if self.exit_sent:return
        self.exit_sent=True
        (self.session/'ui_exit.request').write_text('local_only\n')
        self.button.configure(state='disabled',text='종료 중…')
        self.note.configure(text='저장 완료와 데이터셋 마무리를 기다립니다.')




    def show_button(self,key):
        self.pressed[key]=time.monotonic()
        name={'record':'RECORD','success':'초록','failed':'실패'}[key]
        self.last_button=time.strftime('%H:%M:%S')+'  '+name+' 버튼 입력'

    def update_joint_alignment(self,flow,phase):
        packet=flow.get('joint_alignment',{})
        differences=packet.get('differences_rad',[])
        limit=packet.get('limit_rad',0.)
        age=(time.monotonic_ns()-packet.get('monotonic_ns',0))/1e9
        fresh=(packet.get('fresh',False) and 0<=age<=packet.get('max_age_s',0.)
               and len(differences)==7 and math.isfinite(limit) and limit>0
               and all(math.isfinite(v) for v in differences)
               and phase not in ('finalizing','closed','error'))
        outside=[]
        for i,badge in enumerate(self.joint_badges):
            if not fresh:
                badge.configure(text='J%d\n—'%(i+1),bg='#e2e8ee',fg='#607080')
                continue
            aligned=abs(differences[i])<=limit
            if not aligned:outside.append('J%d'%(i+1))
            badge.configure(text='J%d\n%+.1f°'%(i+1,math.degrees(differences[i])),
                            bg='#d3f9d8' if aligned else '#ffe3e3',
                            fg='#2b8a3e' if aligned else '#c92a2a')
        if not fresh:
            caption='관절 자세 비교 · 수신 대기 / 데이터 갱신 없음'
        else:
            state=('맞춰야 할 관절: '+', '.join(outside)) if outside else '모든 관절 정렬 완료'
            if flow.get('phase')=='homing':state='HOME 복귀 중 · '+state
            elif flow.get('phase') in ('starting','following'):state='추종 중 · '+state
            elif not outside and flow.get('phase')=='ready':state+=' · record로 시작 가능'
            caption='%s  |  차이 = GELLO − Franka · 허용 ±%.1f°'%(state,math.degrees(limit))
        self.alignment_caption.configure(text=caption)

    def tick(self):
        if self.ros is not None and self.ros.ok():
            for _ in range(12):self.ros.spin_once(self.node,timeout_sec=0.)
        for accepted,_ in self.input_guard.drain():self.show_button(accepted)
        for line in self.tail.lines():self.progress.feed(line)
        status_path=self.session/'status.json';status=json.loads(status_path.read_text()) if status_path.is_file() else {}
        state_path=self.session/'ui_state.json';state=json.loads(state_path.read_text()) if state_path.is_file() else {}
        p=self.progress
        phase=state.get('phase','preparing')
        self.phase.configure(text={'preparing':'연결 준비 중','collector_starting':'수집기 준비 중','running':'수집 준비 완료','finalizing':'종료 처리 중','closed':'종료 완료','error':'실행 오류'}.get(phase,phase))
        flow_path=self.session/'episode_flow.json'
        flow=json.loads(flow_path.read_text()) if flow_path.is_file() else {}
        self.update_joint_alignment(flow,phase)
        if phase=='running':
            self.phase.configure(text={'waiting':'수집기 준비 중','ready':'수집 준비 완료','starting':'녹화·추종 준비 중',
                'following':'녹화·추종 중','stopping':'녹화·추종 종료 중','homing':'HOME 이동 중','error':'실행 오류'}.get(flow.get('phase'),'수집 준비 중'))
        self.control_value.configure(text='직렬화 ON · 스무딩 ON' if flow else '제어 연결 준비 중')
        self.values['following'].configure(text='ON' if status.get('following') else 'OFF',foreground='#087f5b' if status.get('following') else '#607080')
        elapsed=time.monotonic()-p.started if p.recording and p.started is not None else 0.
        text=('녹화 중 %.1f초 · %d프레임'%(elapsed,flow.get('recorded_steps',0))) if p.recording else ('저장 처리 / 대기 %d개'%len(p.pending) if p.saving else ('마무리 중' if p.finalizing else '대기'))
        self.values['recording'].configure(text=text)
        self.values['saved'].configure(text=str(p.total)+'개')
        outcomes='성공 %d개 · 실패 %d개'%(p.successes,p.failures)
        unknown=p.total-p.successes-p.failures
        if unknown:outcomes+=' · 미분류 %d개'%unknown
        self.outcome_counts.configure(text=outcomes)
        self.success_duration.configure(text='성공 총 길이 '+format_duration(p.success_duration_s))
        self.values['session'].configure(text=str(len(p.saved))+'개 저장 · 대기 '+str(len(p.pending)))
        colors={'record':'#1971c2','success':'#087f5b','failed':'#c92a2a'}
        for key,badge in self.button_badges.items():
            active=time.monotonic()-self.pressed.get(key,-1e9)<1.5
            badge.configure(bg=colors[key] if active else '#e2e8ee',fg='white' if active else '#405060')
        self.last_button_label.configure(text=self.last_button)
        busy=p.saving or p.finalizing or phase=='finalizing'
        if busy!=self.busy:
            self.bar.start(12) if busy else self.bar.stop();self.busy=busy
        note='GELLO 자세를 맞추고 record를 누르면 추종과 녹화가 시작됩니다.' if phase=='running' and p.episode is None else p.note
        if phase=='running' and p.saving and not p.recording:
            capacity=self.cfg.get('saving',{}).get('max_pending_episodes',3)
            enabled=self.cfg.get('saving',{}).get('enabled',True)
            note=('저장 대기열이 가득 찼습니다. 한 개 저장 완료 후 녹화를 시작하세요.' if len(p.pending)>=capacity else
                  '백그라운드 저장 중 · record 버튼으로 다음 추종·녹화를 시작할 수 있습니다.') if enabled else '저장 완료 후 다음 녹화를 시작하세요.'
        if flow.get('error'):
            note='오류로 추가 수집이 중단됐습니다. 아래 원인을 확인하고, 저장 완료 후 종료하세요.'
        elif flow.get('phase')=='homing':
            note='HOME 복귀 중입니다. 복귀 완료 후 GELLO 자세를 맞추고 record를 누르세요.'
        self.note.configure(text=note if not self.exit_sent else '기존 저장 절차로 종료하고 있습니다. 잠시 기다려주세요.')
        self.error.configure(text=flow.get('error') or state.get('error') or p.error or ('자세 정렬 후 record 버튼으로 추종을 켜세요.' if status.get('blocked') else ''))
        if not self.exit_sent:self.button.configure(state='disabled' if p.recording else 'normal')
        for key,panel in self.panels.items():
            now=time.monotonic();received=self.received.get(key)
            if received is None:continue
            age=0. if self.preview else now-received
            self.camera_labels[key].configure(text='미리보기' if self.preview else ('실시간' if age<1 else '영상 수신 끊김 · %.1f초 전'%age))
            if age<1 and key in self.overlay_captions:
                self.camera_labels[key].configure(text=self.overlay_captions[key])
            size=(max(1,panel.winfo_width()),max(1,panel.winfo_height()))
            stamp=self.image_stamps.get(key);packet=self.packets.get(stamp)
            marker=(received,size,stamp if packet else None,age<1.)
            if self.rendered.get(key)!=marker and size[0]>10 and size[1]>10:
                try:
                    img=self.Image.open(io.BytesIO(self.images[key]));native_size=img.size;img.thumbnail(size)
                    if self.overlay is not None and key==self.overlay.camera and age<1.:
                        try:
                            caption=self.overlay.draw(img,packet,native_size)
                        except (ValueError,KeyError,TypeError) as exc:
                            caption='EEF 표시 대기 · '+str(exc)
                        self.overlay_captions[key]=caption
                        self.camera_labels[key].configure(text=caption)
                    photo=self.ImageTk.PhotoImage(img);panel.configure(image=photo,text='');self.photos[key]=photo;self.rendered[key]=marker
                except Exception as exc:self.camera_labels[key].configure(text='영상 표시 오류: '+str(exc))
        if phase in ('closed','error') and not self.close_scheduled:
            self.close_scheduled=True
            if phase=='closed':self.root.after(1600,self.root.destroy)
        hz=self.cfg.get('ui',{}).get('refresh_hz',10.)
        self.root.after(max(20,int(1000/hz)),self.tick)

    def run(self):
        try:self.root.mainloop()
        finally:
            if self.node is not None:self.node.destroy_node()
            if self.ros is not None and self.ros.ok():self.ros.shutdown()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--session',required=True,type=Path)
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args();Window(args.session,preview=args.preview).run()
