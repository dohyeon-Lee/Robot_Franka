"""Render successful rollout overlays after stopping, from per-frame predictions."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from trajectory import project_plan
from viewer import render_rgb


@lru_cache(maxsize=8)
def font(size):
    path=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    return ImageFont.truetype(str(path),size) if path.is_file() else ImageFont.load_default()


def annotated_frame(raw,record,max_width,transition=False):
    native_w,native_h=record['external_size']
    external_width=round(native_w*raw.shape[0]/native_h)
    if not 0<external_width<raw.shape[1]:raise ValueError('원본 영상의 외부/손목 경계를 확인할 수 없습니다.')
    status=record.get('prediction') or {};plan=record.get('trajectory')
    pixels,note=project_plan(plan,record.get('camera'),[native_w,native_h])
    if pixels is not None:
        pixels=pixels*np.array([(external_width-1)/max(1,native_w-1),(raw.shape[0]-1)/max(1,native_h-1)])
    external=render_rgb(raw[:,:external_width],status.get('display_uv',status.get('uv')),max_width,pixels)
    wrist=raw[:,external_width:]
    wrist_width=max(1,round(wrist.shape[1]*external.shape[0]/wrist.shape[0]))
    wrist=cv2.resize(wrist,(wrist_width,external.shape[0]),interpolation=cv2.INTER_AREA)
    cameras=np.concatenate([external,wrist],axis=1)
    # Keep the annotation legible even on small preview fixtures.
    if cameras.shape[1]<640:
        cameras=cv2.resize(cameras,(640,round(cameras.shape[0]*640/cameras.shape[1])))
    width=cameras.shape[1];header=160
    canvas=Image.new('RGB',(width+width%2,header+cameras.shape[0]+cameras.shape[0]%2),'#101722')
    canvas.paste(Image.fromarray(cameras),(0,header));draw=ImageDraw.Draw(canvas)
    size=max(16,min(25,width//60));small=max(14,size-4)
    skill=status.get('skill_index');code=status.get('code');uv=status.get('uv')
    uv_text='—' if uv is None else '(%+.3f, %+.3f)'%tuple(uv)
    probability=status.get('termination_probability')
    prob='—' if probability is None else '%.3f'%probability
    label='예측 대기' if skill is None else '스킬 #%d · 코드 %s'%(skill+1,code)
    if transition:label='스킬 전환 · '+label
    title='SkillVLA · step %d · %s'%(record['step'],label)
    draw.text((16,7),title,font=font(size),fill='#a3f3ac' if transition else '#eef3fa')
    draw.text((16,42),'Predictor UV %s · 종료 확률 %s'%(uv_text,prob),font=font(size),fill='#b9cadf')
    draw.text((16,78),'초록: 목표 UV · 청록: VSA 보조 full-skill 경로 · 흰색/분홍: 시작/끝',font=font(small),fill='#9aafc8')
    draw.text((16,112),note,font=font(small),fill='#9aafc8' if record.get('camera') else '#ffc07b')
    return np.asarray(canvas).copy(),note


def save_overlay_video(path,frames,records,*,fps,max_width=960):
    if len(frames)!=len(records) or not frames:raise ValueError('원본 영상과 예측 기록의 프레임 수가 다릅니다.')
    path=Path(path);first,_=annotated_frame(frames[0],records[0],max_width)
    height,width=first.shape[:2]
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
    if not writer.isOpened():raise RuntimeError('표시 영상 파일을 열 수 없습니다: '+str(path))
    previous=None;transition_until=-1;missing=0
    try:
        for index,(frame,record) in enumerate(zip(frames,records,strict=True)):
            status=record.get('prediction') or {};current=status.get('skill_index')
            if current is not None and previous is not None and current!=previous:
                transition_until=index+max(1,round(fps))
            if current is not None:previous=current
            rendered,note=annotated_frame(frame,record,max_width,index<transition_until)
            if rendered.shape[:2]!=(height,width):raise ValueError('평가 중 영상 크기가 달라졌습니다.')
            if record.get('trajectory') is not None and record.get('camera') is None:missing+=1
            writer.write(cv2.cvtColor(rendered,cv2.COLOR_RGB2BGR))
    except BaseException:
        writer.release();path.unlink(missing_ok=True);raise
    finally:writer.release()
    return {'path':str(path),'frames':len(frames),'fps':fps,
            'frames_missing_camera_calibration':missing,
            'meaning':'Prediction overlays on the same logical steps as the original video; fixed recording FPS, not wall-clock playback.'}
