from pathlib import Path
import os,tempfile,zipfile
D=Path(__file__).resolve().parent
R=D.parents[2]
os.environ['SPAW_INPUT']=str(R/'tmp/spawrious_cpu_images')
os.environ['SPAW_TEMP']=str(R/'tmp/spawce_checks')
import worker as w
w.torch.set_num_threads(4)
tr,va,te=w.validate()
print('validated',len(tr),len(va),len(te))
with zipfile.ZipFile(R/'notebooks/Spawrious_CE_inputs.zip') as z:
    assert len(z.namelist())==4801 and z.testzip() is None
    assert w.digest(z.read('resnet50-0676ba61.pth'))==w.plan['pretrained_sha256']
print('input zip OK')
print(w.check_images())
w.smoke(w.torch.device('cpu'),w.dataset(tr,True))
print('passed checks')
