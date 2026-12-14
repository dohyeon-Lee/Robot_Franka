"""Open only the external camera for the comparison window; no robot imports."""
import argparse,fcntl,json,os,signal,time
from pathlib import Path
import cv2
import pyzed.sl as sl

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path,required=True);parser.add_argument('--parent',type=int,required=True);args=parser.parse_args();folder=args.folder
 alive=[True]
 for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,lambda *_:alive.__setitem__(0,False))
 def status(value):
  path=folder/'live_status.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False)+'\n');tmp.replace(path)
 root=Path('/home/rllab2/dohyeon/Robot_Franka');lock=(root/'.cache/collect_data.lock').open('a');camera=sl.Camera()
 try:
  fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
  serial=int(json.loads((folder/'current_metadata.json').read_text())['cameras']['side_view_1_left']['serial'])
  params=sl.InitParameters(camera_resolution=sl.RESOLUTION.HD2K,camera_fps=15,depth_mode=sl.DEPTH_MODE.NONE);params.set_from_serial_number(serial);params.camera_image_flip=sl.FLIP_MODE.OFF;params.open_timeout_sec=5
  status({'phase':'opening','serial':serial});result=camera.open(params)
  if result!=sl.ERROR_CODE.SUCCESS:raise RuntimeError('외부 카메라 열기 실패: '+str(result))
  mat=sl.Mat();last=-1.;frames=0
  while alive[0]:
   try:os.kill(args.parent,0)
   except ProcessLookupError:break
   result=camera.grab()
   if result!=sl.ERROR_CODE.SUCCESS:raise RuntimeError('외부 카메라 영상 수신 실패: '+str(result))
   if time.monotonic()-last<.18:continue
   if camera.retrieve_image(mat,sl.VIEW.LEFT)!=sl.ERROR_CODE.SUCCESS:raise RuntimeError('외부 영상 읽기 실패')
   image=cv2.resize(mat.get_data()[:,:,:3],(1280,720));ok,jpeg=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,92])
   if not ok:raise RuntimeError('미리보기 이미지 변환 실패')
   path=folder/'live_external.jpg';tmp=path.with_suffix('.tmp');tmp.write_bytes(jpeg.tobytes());tmp.replace(path)
   frames+=1;last=time.monotonic();status({'phase':'streaming','frames':frames,'wall_time':time.time(),'serial':serial})
 except Exception as exc:status({'phase':'error','error':str(exc)})
 finally:
  camera.close();lock.close()
if __name__=='__main__':main()
