"""Project the checkpoint's decoded base-frame EEF path into rectified RGB."""
import numpy as np


def project_plan(plan,camera,image_size):
    if plan is None:return None,'full-skill 예측 대기'
    if camera is None:return None,'영상 시각과 일치하는 카메라 보정 정보 대기'
    if not camera.get('valid'):return None,'카메라 보정 정보가 유효하지 않아 경로 표시 보류'
    if list(camera.get('image_size',[]))!=list(image_size):return None,'영상과 보정 해상도가 달라 경로 표시 보류'
    points=np.asarray(plan.get('xyz_base_m'),float)
    K=np.asarray(camera.get('K'),float);T=np.asarray(camera.get('T_base_camera'),float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<2 or not np.isfinite(points).all():
        return None,'유효한 3D full-skill 경로 없음'
    if (K.shape!=(3,3) or T.shape!=(4,4) or not np.isfinite(K).all() or not np.isfinite(T).all()
        or min(K[0,0],K[1,1])<=0 or not np.allclose(T[3],[0,0,0,1])
        or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-5)
        or not np.isclose(np.linalg.det(T[:3,:3]),1,atol=1e-5)):
        return None,'카메라 행렬이 유효하지 않아 경로 표시 보류'
    # T_base_camera maps camera into robot base, so projection uses its inverse.
    inverse=np.linalg.inv(T)
    camera_points=points@inverse[:3,:3].T+inverse[:3,3]
    visible=camera_points[:,2]>1e-5
    pixels=np.full((len(points),2),np.nan)
    uvw=camera_points[visible]@K.T
    pixels[visible]=uvw[:,:2]/uvw[:,2:3]
    inside=visible&np.isfinite(pixels).all(-1)
    inside&=(pixels[:,0]>=0)&(pixels[:,0]<image_size[0])&(pixels[:,1]>=0)&(pixels[:,1]<image_size[1])
    return pixels,'VSA 보조 EEF 경로 · 화면 안 %d/%d점 · 재계획 step %d'%(
        int(inside.sum()),len(points),int(plan['plan_step']))
