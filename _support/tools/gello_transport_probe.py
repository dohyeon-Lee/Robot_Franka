"""Read-only 60-second DDS/TCP comparison. Never imports robot/GELLO drivers."""
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import threading
import time
from datetime import datetime

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64MultiArray

REMOTE = r'''
import json, socket, threading, time
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64MultiArray
cfg=CONFIG
sock=socket.create_connection((cfg['host'],cfg['port']),timeout=10)
sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
sock.settimeout(.2)
rclpy.init()
node=rclpy.create_node('dohyeon_transport_probe_sender')
pub=node.create_publisher(Float64MultiArray,cfg['topic'],QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
start=time.monotonic(); stop=threading.Event()
stats={k:dict(sent=0,max_source_gap_s=0.,errors=0) for k in ['dds','tcp']}
last={}
def sent(kind):
 now=time.monotonic()
 if kind in last:stats[kind]['max_source_gap_s']=max(stats[kind]['max_source_gap_s'],now-last[kind])
 last[kind]=now;stats[kind]['sent']+=1
def tcp():
 seq=0;deadline=time.monotonic()
 while not stop.is_set() and time.monotonic()-start<cfg['seconds']:
  try:
   sock.sendall((json.dumps([seq,time.monotonic_ns()])+'\n').encode());sent('tcp')
  except OSError as exc:
   stats['tcp']['errors']+=1
   print(json.dumps(dict(kind='tcp_error',error=str(exc))),flush=True)
   break
  seq+=1;deadline+=.05
  stop.wait(max(0,deadline-time.monotonic()))
thread=threading.Thread(target=tcp);thread.start()
def publish():
 seq=stats['dds']['sent']
 pub.publish(Float64MultiArray(data=[float(seq),float(time.monotonic_ns())]+[0.]*6));sent('dds')
timer=node.create_timer(.05,publish)
print(json.dumps(dict(kind='ready',topic=cfg['topic'])),flush=True)
try:
 next_report=start+1
 while time.monotonic()-start<cfg['seconds']:
  rclpy.spin_once(node,timeout_sec=.02)
  if time.monotonic()>=next_report:
   print(json.dumps(dict(kind='source_health',stats=stats)),flush=True);next_report+=1
finally:
 stop.set();thread.join(timeout=1);sock.close()
 node.destroy_node();rclpy.shutdown()
 print(json.dumps(dict(kind='finished',stats=stats)),flush=True)
'''


def main():
    folder=Path('/home/rllab2/dohyeon/Robot_Franka/datasets/connection_checks')/datetime.now().strftime('%Y%m%d_%H%M%S')
    folder.mkdir(parents=True)
    listener=socket.socket();listener.bind(('192.168.0.101',0));listener.listen(1);listener.settimeout(15)
    config=dict(host='192.168.0.101',port=listener.getsockname()[1],seconds=60,
                topic='/dohyeon/transport_probe_'+str(os.getpid()))
    (folder/'config.json').write_text(json.dumps(config,indent=2))
    samples={'dds':[],'tcp':[]}; remote=[]; errors=[]; stopped=threading.Event()
    def receive_tcp():
        conn=None
        try:
            conn,_=listener.accept();conn.settimeout(.2);buffer=b''
            while not stopped.is_set():
                try:block=conn.recv(65536)
                except socket.timeout:continue
                if not block:break
                now=time.monotonic_ns();buffer+=block
                while b'\n' in buffer:
                    line,buffer=buffer.split(b'\n',1);seq,stamp=json.loads(line)
                    samples['tcp'].append(dict(seq=seq,source_ns=stamp,receive_ns=now))
        except Exception as exc:errors.append('tcp: '+repr(exc))
        finally:
            if conn:conn.close()
    receiver=threading.Thread(target=receive_tcp);receiver.start()
    rclpy.init();node=rclpy.create_node('dohyeon_transport_probe_receiver')
    def receive_dds(msg):
        samples['dds'].append(dict(seq=int(msg.data[0]),source_ns=int(msg.data[1]),receive_ns=time.monotonic_ns()))
    sub=node.create_subscription(Float64MultiArray,config['topic'],receive_dds,
                                QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
    code=REMOTE.replace('CONFIG',repr(config))
    command=shlex.join(['/bin/bash','+m','-ic','init\nexport ROS_DOMAIN_ID=1\nexport ROS_LOCALHOST_ONLY=0\n'+
                       shlex.join(['/usr/bin/python3','-B','-u','-c',code])])
    log=(folder/'ssh.log').open('w')
    child=subprocess.Popen(['/bin/bash','+m','-ic','gello -T -o ConnectTimeout=5 -- '+shlex.quote(command)],
        stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=log,text=True,start_new_session=True)
    def receive_health():
        for line in child.stdout:
            try:remote.append(dict(receive_ns=time.monotonic_ns(),data=json.loads(line)))
            except ValueError:errors.append('remote text: '+line.strip())
    health=threading.Thread(target=receive_health);health.start()
    print('MEASURING '+str(folder),flush=True)
    started=time.monotonic();last_spin=time.monotonic();max_spin_gap=0.
    try:
        while child.poll() is None and time.monotonic()-started<80:
            now=time.monotonic();max_spin_gap=max(max_spin_gap,now-last_spin);last_spin=now
            rclpy.spin_once(node,timeout_sec=.02)
        for _ in range(10):rclpy.spin_once(node,timeout_sec=.02)
    finally:
        if child.poll() is None:
            errors.append('remote timeout');child.terminate()
        child.wait(timeout=5);stopped.set();listener.close();receiver.join(timeout=2);health.join(timeout=2)
        node.destroy_node();rclpy.shutdown();log.close()
    summary=dict(remote_exit=child.returncode,errors=errors,max_local_spin_gap_s=max_spin_gap)
    for kind,rows in samples.items():
        gaps=[(b['receive_ns']-a['receive_ns'])/1e9 for a,b in zip(rows,rows[1:])]
        sequences=[b['seq']-a['seq']-1 for a,b in zip(rows,rows[1:])]
        summary[kind]=dict(received=len(rows),first_seq=rows[0]['seq'] if rows else None,
            last_seq=rows[-1]['seq'] if rows else None,max_gap_s=max(gaps,default=0),
            gaps_over_200ms=sum(g>.2 for g in gaps),gaps_over_1s=sum(g>1 for g in gaps),
            gaps_over_2s=sum(g>2 for g in gaps),missing_between_received=sum(max(0,n) for n in sequences),
            out_of_order=sum(n < -1 for n in sequences))
        (folder/(kind+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows))
    (folder/'source.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in remote))
    finished=[row['data'] for row in remote if row['data'].get('kind')=='finished']
    summary['source']=finished[-1]['stats'] if finished else None
    summary['limitations']='Synthetic 20 Hz messages; no motors/cameras/encoding. Receive gaps, not synchronized one-way latency.'
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
