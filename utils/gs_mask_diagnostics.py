"""Paired direct/rendered sample ranking; bounded image export, no extra render."""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F


def scores(probability, gt):
    binary = probability > .5
    truth = gt > .5
    intersection = (binary & truth).sum((-1,-2))
    union = (binary | truth).sum((-1,-2))
    return (intersection.float()+1e-6)/(union.float()+1e-6)


def error_rgb(probability, gt):
    binary, truth = probability > .5, gt > .5
    # TP green, FP red, FN blue; true background black.
    return torch.stack((binary & ~truth, binary & truth, ~binary & truth)).float()


def item_value(value, index):
    if torch.is_tensor(value):
        return value[index].detach().cpu().tolist()
    if isinstance(value,(list,tuple)):
        return item_value(value[index],0) if torch.is_tensor(value[index]) and value[index].ndim else str(value[index])
    return str(value)


class GSMaskDiagnostics:
    def __init__(self, root, top_k=20, min_drop=0):
        if top_k < 1:
            raise ValueError('top_k must be positive')
        self.root = Path(root)/'gs_mask_diagnostics'
        self.root.mkdir(parents=True,exist_ok=True)
        self.rows_path = self.root/'all_samples.jsonl'
        if self.rows_path.exists():
            raise FileExistsError(f'{self.rows_path} already exists; choose a new experiment name')
        self.top_k,self.min_drop = top_k,min_drop
        self.top,self.count = [],0

    @torch.no_grad()
    def observe(self,pred,images,views,text):
        direct=pred['direct_referring_mask_pred'].detach().float().sigmoid()
        rendered=pred['referring_mask_probability'].detach().float()
        alpha=pred['rendered_alpha'].detach().float()
        gt=torch.stack([v['referring_mask'] for v in views],1).float()
        if direct.shape != gt.shape or rendered.shape != gt.shape or alpha.shape != gt.shape:
            raise ValueError('Expected matching [B,V,H,W] diagnostics maps')
        truth=gt>.5
        direct_global=scores(direct.flatten(1,2).unsqueeze(1),gt.flatten(1,2).unsqueeze(1)).flatten()
        render_global=scores(rendered.flatten(1,2).unsqueeze(1),gt.flatten(1,2).unsqueeze(1)).flatten()
        dv,rv=scores(direct,gt),scores(rendered,gt)
        # Width-three band around the GT boundary, for diagnosis only.
        flat=gt.flatten(0,1)[:,None]
        band=(F.max_pool2d(flat,3,1,1)-(-F.max_pool2d(-flat,3,1,1)))[:,0]>0
        band=band.reshape_as(truth)
        for b in range(len(images)):
            db,rb=direct[b]>.5,rendered[b]>.5
            t=truth[b]
            row=dict(sample_index=self.count,direct_iou=float(direct_global[b]),
                     rendered_iou=float(render_global[b]),iou_drop=float(direct_global[b]-render_global[b]),
                     direct_iou_per_view=dv[b].cpu().tolist(),rendered_iou_per_view=rv[b].cpu().tolist())
            if 'geometry_fusion_diagnostics' in pred:
                row['geometry_fusion'] = pred['geometry_fusion_diagnostics'][b]
            self.count+=1
            for key in ('scene_id','object_id','ann_id','description','text','sentence','input_ids'):
                if key in text:row[key]=item_value(text[key],b)
            row['frame_ids']=[item_value(v['frame_id'],b) if 'frame_id' in v else i for i,v in enumerate(views)]
            row.update(alpha_mean=float(alpha[b].mean()),
                target_alpha_mean=float(alpha[b][t].mean()) if t.any() else None,
                target_fraction_alpha_below_05=float((alpha[b][t]<.5).float().mean()) if t.any() else None)
            for label,binary in [('direct',db),('rendered',rb)]:
                row[label+'_false_negative_pixels']=int((~binary&t).sum())
                row[label+'_false_positive_pixels']=int((binary&~t).sum())
                errors=binary!=t
                row[label+'_boundary_error_pixels']=int((errors&band[b]).sum())
                row[label+'_nonboundary_error_pixels']=int((errors&~band[b]).sum())
            with self.rows_path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
            if row['iou_drop'] <= self.min_drop:
                continue
            worst=min(self.top,key=lambda r:r['iou_drop']) if self.top else None
            if len(self.top)>=self.top_k:
                if row['iou_drop']<=worst['iou_drop']:continue
                slot=worst['slot'];self.top.remove(worst)
            else:slot=len(self.top)
            row['slot']=slot
            self.top.append(row)
            folder=self.root/f'slot_{slot:03d}'
            folder.mkdir(exist_ok=True)
            (folder/'metadata.json').write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
            for v in range(images.shape[1]):
                panels=[images[b,v],gt[b,v],direct[b,v],rendered[b,v],alpha[b,v],
                        error_rgb(direct[b,v],gt[b,v]),error_rgb(rendered[b,v],gt[b,v])]
                labels=['RGB','GT','Direct probability','Rendered probability','Alpha','Direct errors','Rendered errors']
                h,w=gt.shape[-2:]
                canvas=Image.new('RGB',(w*len(panels),h+40),'white');draw=ImageDraw.Draw(canvas)
                for j,(label,panel) in enumerate(zip(labels,panels)):
                    panel=panel.detach().float().cpu().clamp(0,1)
                    if panel.ndim==2:panel=panel[None].expand(3,-1,-1)
                    image=Image.fromarray((panel.permute(1,2,0).numpy()*255).round().astype('uint8'))
                    canvas.paste(image,(j*w,40));draw.text((j*w+3,3),label,fill='black')
                draw.text((3,23),f"view={v} direct IoU={dv[b,v]:.4f} rendered IoU={rv[b,v]:.4f}",fill='black')
                canvas.save(folder/f'view_{v:02d}.png')
                np.savez_compressed(folder/f'view_{v:02d}.npz',gt=truth[b,v].cpu().numpy(),
                    direct=direct[b,v].cpu().numpy(),rendered=rendered[b,v].cpu().numpy(),alpha=alpha[b,v].cpu().numpy())
            self.write_ranking()
        (self.root/'progress.json').write_text(json.dumps(dict(processed_samples=self.count,top_k=self.top_k)))

    def write_ranking(self):
        columns=['rank','slot','sample_index','scene_id','object_id','ann_id','direct_iou','rendered_iou',
                 'iou_drop','direct_false_negative_pixels','rendered_false_negative_pixels',
                 'direct_false_positive_pixels','rendered_false_positive_pixels','target_alpha_mean']
        with (self.root/'top_drops.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader()
            for rank,row in enumerate(sorted(self.top,key=lambda r:r['iou_drop'],reverse=True),1):
                writer.writerow(dict(row,rank=rank))
