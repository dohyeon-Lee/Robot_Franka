"""Serve the fixed first RGB frames of one training episode for comparison."""
import json
from pathlib import Path


class ReferenceDemo:
    def __init__(self,directory,alpha=.5):
        self.directory=Path(directory)
        self.manifest=json.loads((self.directory/'manifest.json').read_text())
        self.files={camera:self.directory/(camera+'.png') for camera in ('external','wrist')}
        if not all(path.is_file() for path in self.files.values()):
            raise ValueError('데모의 외부/손목 첫 프레임 이미지가 없습니다.')
        m=self.manifest
        if m['fps']<=0 or m['frames']<1:raise ValueError('데모 길이 정보가 잘못됐습니다.')
        self.info={'available':True,'episode_index':m['episode_index'],'frame_index':0,
                   'alpha':alpha,'dataset':m['dataset_path']}

    def serve(self,handler,camera):
        data=self.files[camera].read_bytes()
        try:
            handler.send_response(200);handler.send_header('Content-Type','image/png')
            handler.send_header('Content-Length',str(len(data)));handler.end_headers()
            handler.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
