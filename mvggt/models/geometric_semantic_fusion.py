"""Transfer 2D probabilities to fixed Gaussians using predicted depth visibility."""
import torch
import torch.nn.functional as F


def fuse_visible_probabilities(means, valid, probabilities, depth, c2w, intrinsics,
                               fallback, image_size, relative_tolerance=.05,
                               absolute_tolerance=.01, min_views=2, chunk_size=65536,
                               check_depth=True):
    """Uniform average of geometrically valid views; fallback if under-observed.

    All geometry is detached. Only sampled probabilities retain gradients.
    Absolute tolerance has the units of the predicted reconstruction.
    """
    if relative_tolerance < 0 or absolute_tolerance < 0 or min_views < 1 or chunk_size < 1:
        raise ValueError('Invalid geometric fusion thresholds/chunk size')
    b, v, hp, wp = probabilities.shape
    h, w = image_size
    if depth.shape != probabilities.shape or min_views > v:
        raise ValueError('Depth/probability shapes must match and min_views <= input views')
    if means.shape[:2] != valid.shape or fallback.shape != valid.shape:
        raise ValueError('Gaussian geometry, valid mask and fallback must align')
    diagnostics=[];outputs=[]
    with torch.autocast(device_type=means.device.type, enabled=False):
        poses=torch.linalg.inv(c2w.detach().float())
        k=intrinsics.detach().float(); depth=depth.detach().float()
        xyz=means.detach().float()
        for batch in range(b):
            chunks=[];supported=0;valid_count=int(valid[batch].sum()); observations=0
            for start in range(0,means.shape[1],chunk_size):
                stop=min(start+chunk_size,means.shape[1])
                points=xyz[batch,start:stop]
                total=points.new_zeros(len(points));count=points.new_zeros(len(points))
                for view in range(v):
                    with torch.no_grad():
                        camera=points@poses[batch,view,:3,:3].T+poses[batch,view,:3,3]
                        pixel=camera@k[batch,view].T
                        uv=pixel[:,:2]/pixel[:,2:].clamp_min(1e-8)
                        inside=(camera[:,2]>1e-6)&torch.isfinite(camera).all(-1)&torch.isfinite(uv).all(-1)
                        inside=inside&(uv[:,0]>=0)&(uv[:,0]<=w-1)&(uv[:,1]>=0)&(uv[:,1]<=h-1)
                        grid=torch.stack((2*uv[:,0]/max(wp-1,1)-1,2*uv[:,1]/max(hp-1,1)-1),-1)
                        grid=torch.nan_to_num(grid,nan=2.,posinf=2.,neginf=-2.).reshape(1,1,-1,2)
                        observed=F.grid_sample(depth[batch:batch+1,view:view+1],grid,
                            align_corners=True,mode='bilinear',padding_mode='zeros').flatten()
                        tolerance=torch.maximum(observed.abs()*relative_tolerance,observed.new_tensor(absolute_tolerance))
                        accept=inside&torch.isfinite(observed)&(observed>1e-6)
                        if check_depth:
                            accept=accept&((camera[:,2]-observed).abs()<=tolerance)
                        accept=accept&valid[batch,start:stop]
                    sample=F.grid_sample(probabilities[batch:batch+1,view:view+1].float(),grid,
                        align_corners=True,mode='bilinear',padding_mode='zeros').flatten()
                    total=total+torch.where(accept,sample,torch.zeros_like(sample))
                    count=count+accept.float()
                enough=(count>=min_views)&valid[batch,start:stop]
                fused=total/count.clamp_min(1)
                chunks.append(torch.where(enough,fused,fallback[batch,start:stop]))
                supported+=int(enough.sum());observations+=int(count.sum())
            outputs.append(torch.cat(chunks))
            diagnostics.append(dict(valid_gaussians=valid_count,geometry_supported_gaussians=supported,
                supported_fraction=supported/max(valid_count,1),fallback_fraction=1-supported/max(valid_count,1),
                mean_valid_views=observations/max(valid_count,1)))
    return torch.stack(outputs)*valid,diagnostics
