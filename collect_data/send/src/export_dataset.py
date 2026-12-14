"""Build a success-only LeRobot dataset using the installed official editor."""
import json
from pathlib import Path
import shutil
import sys


def episode_rows(root):
    import pyarrow.parquet as pq
    rows=[]
    for file in sorted((Path(root)/'meta/episodes').rglob('*.parquet')):
        rows.extend(pq.read_table(file).to_pylist())
    rows.sort(key=lambda row:row['episode_index'])
    info=json.loads((Path(root)/'meta/info.json').read_text())
    if [row['episode_index'] for row in rows]!=list(range(info['total_episodes'])):
        raise ValueError('에피소드 메타데이터가 완전하지 않습니다. 수집기를 정상 종료하세요.')
    if sum(row['length'] for row in rows)!=info['total_frames']:
        raise ValueError('에피소드 프레임 수가 데이터셋 정보와 일치하지 않습니다.')
    return rows


def selection(root, full=False):
    rows=episode_rows(root)
    successful=[row['episode_index'] for row in rows
                if row.get('stats/success/min')==[1.] and row.get('stats/success/max')==[1.]]
    keep=[row['episode_index'] for row in rows] if full else successful
    if not keep:
        raise ValueError('업로드할 '+('에피소드' if full else '성공 에피소드')+'가 없습니다.')
    return dict(total=len(rows),success=len(successful),selected=keep,
                frames=sum(rows[i]['length'] for i in keep))


def validate_export(root, expected_episodes, expected_frames, success_only):
    import pyarrow.parquet as pq
    rows=episode_rows(root)
    if len(rows)!=expected_episodes or sum(row['length'] for row in rows)!=expected_frames:
        raise ValueError('변환된 데이터셋의 에피소드/프레임 수가 일치하지 않습니다.')
    counts={}
    for path in (Path(root)/'data').rglob('*.parquet'):
        table=pq.read_table(path,columns=['episode_index','success'],use_threads=False)
        for row in table.to_pylist():
            index=int(row['episode_index']);counts[index]=counts.get(index,0)+1
            outcome=row['success']
            if isinstance(outcome,list):outcome=outcome[0] if len(outcome)==1 else None
            if outcome!=(1. if success_only else 0.):
                raise ValueError('변환된 데이터에 다른 결과의 프레임이 포함되어 있습니다.')
    if counts!={int(row['episode_index']):int(row['length']) for row in rows}:
        raise ValueError('변환된 실제 프레임 수가 메타데이터와 다릅니다.')
    import av
    info=json.loads((Path(root)/'meta/info.json').read_text())
    for key,feature in info['features'].items():
        if feature.get('dtype')!='video':continue
        files={}
        for row in rows:
            pair=(row[f'videos/{key}/chunk_index'],row[f'videos/{key}/file_index'])
            files[pair]=files.get(pair,0)+row['length']
        for (chunk,index),expected in files.items():
            path=Path(root)/info['video_path'].format(video_key=key,chunk_index=chunk,file_index=index)
            with av.open(str(path)) as video:
                if video.streams.video[0].frames!=expected:
                    raise ValueError('영상 프레임 수가 action과 다릅니다: '+str(path.name))


def export_selected(source, destination, selected, success_only=True, progress=None, video_cache=None):
    source,destination=Path(source),Path(destination)
    original=source/'lerobot';output=destination/'lerobot'
    rows=episode_rows(original)
    mapping={old:new for new,old in enumerate(selected)}
    sidecars=original/'meta/camera_calibration'
    sidecar_jobs=len(selected) if sidecars.is_dir() else 0
    if len(mapping)==len(rows):
        if progress:
            files=[p for p in original.rglob('*') if p.is_file() and not {'.cache','__pycache__'}.intersection(p.relative_to(original).parts)]
            progress.set_total(len(files)+sidecar_jobs+2)
        def copy(src,dst):
            result=shutil.copy2(src,dst)
            if progress:progress.advance(detail='원본 복사 · '+Path(src).name)
            return result
        shutil.copytree(original,output,ignore=shutil.ignore_patterns('.cache','__pycache__'),copy_function=copy)
    else:
        # Reuse the camera-resolution statistics fix from collection. This
        # changes library validation in this process only, never the source.
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
        from stats_compat import install
        install()
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.datasets import dataset_tools
        from editor_compat import compatible_editor
        dataset=LeRobotDataset(repo_id='local/'+source.name,root=original,download_videos=False)
        removed=[row['episode_index'] for row in rows if row['episode_index'] not in mapping]
        if progress:
            video_jobs=sum(len({(rows[i][f'videos/{key}/chunk_index'],rows[i][f'videos/{key}/file_index'])
                                for i in selected}) for key in dataset.meta.video_keys)
            data_jobs=len({(rows[i]['data/chunk_index'],rows[i]['data/file_index']) for i in selected})
            progress.set_total(video_jobs+data_jobs+len(selected)+sidecar_jobs+2)
            from progress import observe_editor
            with compatible_editor(dataset_tools,video_cache),observe_editor(progress):
                dataset_tools.delete_episodes(dataset,removed,output_dir=output,repo_id='local/'+source.name)
        else:
            with compatible_editor(dataset_tools,video_cache):
                dataset_tools.delete_episodes(dataset,removed,output_dir=output,repo_id='local/'+source.name)
    # Official editing preserves frame features (including K/T matrices),
    # but does not copy our supplementary per-episode calibration sidecars.
    if sidecars.is_dir():
        target=output/'meta/camera_calibration';target.mkdir(parents=True,exist_ok=True)
        for old,new in mapping.items():
            path=sidecars/f'episode_{old:06d}.json'
            if not path.is_file():raise ValueError('캘리브레이션 파일 누락: '+path.name)
            document=json.loads(path.read_text())
            document['episode_index']=new
            document['source_episode_index']=old
            (target/f'episode_{new:06d}.json').write_text(json.dumps(document,indent=2)+'\n')
            if progress:progress.advance(detail='캘리브레이션 %d/%d'%(new+1,len(selected)))
    (output/'meta/source_episodes.json').write_text(json.dumps(dict(
        success_only=success_only,source_dataset=source.name,
        episodes=[dict(episode_index=new,source_episode_index=old) for old,new in mapping.items()]),indent=2)+'\n')
    if progress:progress.advance(detail='에피소드 번호 기록 완료')
    validate_export(output,len(selected),sum(rows[i]['length'] for i in selected),success_only=success_only)
    if progress:progress.advance(detail='변환 데이터 검증 완료')
    return destination


def export_success(source,destination,selected,progress=None):
    return export_selected(source,destination,selected,success_only=True,progress=progress)
