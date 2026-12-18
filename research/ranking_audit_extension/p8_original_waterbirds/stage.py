from pathlib import Path
import ast,json,hashlib,shutil
D=Path(__file__).resolve().parent
src=D.parents[2]/'baselines/poter'
p2=D.parent/'p2_waterbirds'
def read(p):return p.read_text(encoding='utf8')
def grab(name,names):
    s=read(src/name)
    return '\n\n'.join(ast.get_source_segment(s,x) for x in ast.parse(s).body if getattr(x,'name',None) in names)
head='''# POTER by Jo et al., https://github.com/Sung-Ho-Jo/POTER
# Waterbirds functions from the project's vendored copy. No Auto-ESS.
import numpy as np,torch,torchvision,warnings
from torch import nn
from torchvision import transforms
model_attributes={'resnet50':{'target_resolution':(224,224)}}
_IMAGENET_MEAN=(.485,.456,.406)
_IMAGENET_STD=(.229,.224,.225)
'''
code=head+grab('ot_reweight.py',['compute_ot_potentials','compute_sample_weights'])+'\n\n'+grab('data/cub_dataset.py',['get_transform_cub'])+'\n\n'+grab('extract_features.py',['_ResNet50FeatureExtractor'])+'\n'
assert 'def compute_sample_weights' in code
(D/'upstream.py').write_bytes(code.encode())
shutil.copyfile(D.parents[2]/'data/waterbirds/metadata.csv',D/'metadata.csv')
old=json.loads(read(p2/'P2_protocol.json'))
cfg={k:old[k] for k in ['metadata_sha256','archive_sha256','images_sha256','url']}
cfg.update(pretrained_sha256=old['train']['pretrained_sha256'],seeds=list(range(81001,81006)),source_sha256=hashlib.sha256(code.encode()).hexdigest(),experiment='P8-WB-original-config-v1',design='Fixed released Waterbirds configuration. No grid search. Pre-specified primary G on validation-selected checkpoints. R, D, group macro and epoch 300 secondary. Paired t 95% intervals conditional on fixed weights and data. Exploratory external validity check after P7.')
(D/'protocol.json').write_text(json.dumps(cfg,indent=2))
inputsrc=read(p2/'check_input.py').replace('from historical import sha256_file','from common import sha256_file').replace('P2_protocol.json','protocol.json')
(D/'inputs.py').write_text(inputsrc,encoding='utf8')
