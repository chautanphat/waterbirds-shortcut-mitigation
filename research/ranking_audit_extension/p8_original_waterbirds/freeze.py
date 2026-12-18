"""Rebuild on verified Stanford JPEGs. Do not overwrite the locked vectors."""
from common import *
from upstream import compute_ot_potentials,compute_sample_weights,get_transform_cub,_ResNet50FeatureExtractor
import torch,torchvision,sys
from PIL import Image
@torch.no_grad()
def build(root,out):
    out.mkdir(exist_ok=True,parents=True)
    tr,va,te,ref=splits()
    verify(root)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(3)
    # Match the original extraction script's PyTorch convolution default on Ampere/Ada.
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    model=_ResNet50FeatureExtractor().eval().to(dev)
    check(sha256_file(Path(torch.hub.get_dir())/'checkpoints/resnet50-0676ba61.pth')==cfg['pretrained_sha256'],'V1')
    tf=get_transform_cub('resnet50',False,False)
    def extract(rows):
        blocks=[]
        for i in range(0,len(rows),32):
            if i%640==0:print('Embedding',i,len(rows),flush=True)
            images=[]
            for name in rows.img_filename.iloc[i:i+32]:
                with Image.open(root/name) as im:images.append(tf(im.convert('RGB')))
            blocks.append(model(torch.stack(images).to(dev)).cpu().numpy())
        return np.concatenate(blocks)
    x,z=extract(tr),extract(ref)
    save_vectors(x,z,out,dev)
def save_vectors(x,z,out,dev):
    tr,va,te,ref=splits()
    check(x.shape==(4795,2048) and z.shape==(599,2048),'feature shape')
    f=compute_ot_potentials(x,tr.y,z,ref.y,reg_scale=.03,device=dev)
    a=compute_sample_weights(f,tr.y,f_power=.1,clip_cap=20).astype('float32')
    vec=assignments(a,tr)
    p=a.astype(float)/a.astype(float).sum()
    mass=np.bincount(tr.y,weights=p)
    info=dict(features_sha256=sha(x.tobytes()+z.tobytes()),poter_A_sha256=sha(a.tobytes()),temperature=.1*np.median(f-f.min()),ess=1/(p@p),class_mass=mass.tolist(),group_mass=np.bincount(tr.g,weights=p).tolist(),tv_A={k:float(abs(p-w.astype(float)/w.astype(float).sum()).sum()/2) for k,w in vec.items()},torch=str(torch.__version__),torchvision=str(torchvision.__version__),device=torch.cuda.get_device_name() if dev=='cuda' else dev,ref_size=len(ref),unique_weights=len(np.unique(a)))
    print(info)
    np.savez_compressed(out/'frozen.npz',ids=tr.img_id.to_numpy(),ref=ref.img_id.to_numpy(),f=f,**vec)
    (out/'diagnostics.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
