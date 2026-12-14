"""Read-only ROS viewer: saved reference on the left, current view on the right."""
import argparse,io,time,json,subprocess,os
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from PIL import Image,ImageTk,ImageOps

def main():
 p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--standalone',action='store_true');args=p.parse_args();folder=args.folder
 root=tk.Tk();root.title('외부 카메라 · 이전 / 현재 비교');root.geometry('1500x650');root.minsize(900,430)
 root.bind('<Escape>',lambda e:root.attributes('-fullscreen',False));root.bind('<F11>',lambda e:root.attributes('-fullscreen',not root.attributes('-fullscreen')))
 style=ttk.Style(root);style.configure('TLabel',font=('Noto Sans CJK KR',12));style.configure('TButton',font=('Noto Sans CJK KR',11))
 ttk.Label(root,text='왼쪽: 충돌 전 저장 영상  ·  오른쪽: 현재 외부 카메라  |  스위치·문 경계·책상 모서리를 비교하세요.').pack(pady=10)
 panels=ttk.Frame(root);panels.pack(fill='both',expand=True);labels=[];photos=[None,None]
 for i,title in enumerate(['이전 · 47번 데모 시작 화면','현재 · 외부 카메라']):
  panels.columnconfigure(i,weight=1,uniform='view');cell=ttk.Frame(panels);cell.grid(row=0,column=i,sticky='nsew',padx=8)
  ttk.Label(cell,text=title).pack(anchor='w');label=tk.Label(cell,bg='#17212b');label.pack(fill='both',expand=True);labels.append(label)
 panels.rowconfigure(0,weight=1)
 status=ttk.Label(root,text='현재 화면 연결 중');status.pack(pady=8)
 reference=Image.open(folder/'before_side_view_1_left.png').convert('RGB');current=[Image.open(folder/'current_side_view_1_left.jpg').convert('RGB')];received=[None];paused=tk.BooleanVar(value=False)
 ttk.Checkbutton(root,text='현재 화면 고정',variable=paused).pack(pady=(0,8))
 node=None;camera_worker=None;live_stamp=[None]
 if args.standalone:
  (folder/'live_external.jpg').unlink(missing_ok=True)
  (folder/'live_status.json').unlink(missing_ok=True)
  camera_log=(folder/'camera_preview.log').open('w')
  camera_worker=subprocess.Popen(['/home/rllab2/dohyeon/Robot_Franka/envs/dohyeon_droid/bin/python','-B','-u',str(Path(__file__).with_name('external_camera_preview.py')),'--folder',str(folder),'--parent',str(os.getpid())],stdin=subprocess.DEVNULL,stdout=camera_log,stderr=subprocess.STDOUT)
 else:
  import rclpy
  from rclpy.qos import QoSProfile,ReliabilityPolicy
  from sensor_msgs.msg import CompressedImage
  rclpy.init();node=rclpy.create_node('dohyeon_external_comparison_read_only')
  def on_image(msg):
   if paused.get():return
   current[0]=Image.open(io.BytesIO(bytes(msg.data))).convert('RGB');received[0]=time.monotonic()
  node.create_subscription(CompressedImage,'/droid_ros/camera/side_view_1_left/image_raw/compressed',on_image,QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
 def tick():
  if node is not None and rclpy.ok():
   for _ in range(4):rclpy.spin_once(node,timeout_sec=0.)
  if args.standalone and not paused.get():
   path=folder/'live_external.jpg'
   try:
    stamp=path.stat().st_mtime_ns
    if stamp!=live_stamp[0]:
     current[0]=Image.open(path).convert('RGB');received[0]=time.monotonic();live_stamp[0]=stamp
   except OSError:pass
  for i,im in enumerate([reference,current[0]]):
   size=(max(20,labels[i].winfo_width()),max(20,labels[i].winfo_height()));view=ImageOps.contain(im,size)
   photos[i]=ImageTk.PhotoImage(view);labels[i].configure(image=photos[i])
  age=None if received[0] is None else time.monotonic()-received[0]
  status.configure(text='현재 화면 고정 중' if paused.get() else ('실시간 수신 중' if age is not None and age<1 else '마지막 수신 화면 표시 중 · 수집 프로그램 종료 시 영상 갱신도 멈춥니다.'))
  if args.standalone:
   try:
    live=json.loads((folder/'live_status.json').read_text())
    if live.get('phase')=='error':status.configure(text=live.get('error'))
   except (OSError,ValueError):pass
   if age is not None and age<1 and not paused.get():status.configure(text='외부 카메라 실시간 미리보기 · 수집 재개 전 이 비교창을 닫아주세요.')
  root.after(200,tick)
 root.after(100,tick)
 try:root.mainloop()
 finally:
  if node is not None:
   node.destroy_node()
   if rclpy.ok():rclpy.shutdown()
  if camera_worker is not None and camera_worker.poll() is None:
   camera_worker.terminate()
   try:camera_worker.wait(timeout=8)
   except subprocess.TimeoutExpired:camera_worker.kill();camera_worker.wait()
if __name__=='__main__':main()
