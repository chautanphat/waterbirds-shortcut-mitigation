"""Regenerate the exact B2 manifest from a supplied parent CSV; no images/network needed."""
import argparse
from hashlib import sha256
from pathlib import Path
import pandas as pd

def rebuild(parent, output):
    frame=pd.read_csv(parent)
    prefix='/kaggle/working/nicopp_data/public_dg_0416/train/'
    frame['img_path']=frame.img_path.str.removeprefix(prefix)
    if not frame.img_id.is_unique or not frame.img_path.is_unique:
        raise ValueError('Duplicate image identifiers')
    tr=frame[frame.split_name.eq('train')]
    parts=[frame[~frame.split_name.eq('train')],tr[tr.role.eq('C')]]
    for y,n in enumerate([2400,1200,200,400,400,800]):
        aligned=tr[tr.y.eq(y)&tr.role.eq('A')].copy()
        aligned['rank']=aligned.img_path.map(lambda p:sha256(('B2-v1:20261208:'+p).encode()).hexdigest())
        need=n-len(tr[tr.y.eq(y)&tr.role.eq('C')])
        if not 0<need<=len(aligned): raise ValueError('Insufficient aligned pool')
        parts.append(aligned.sort_values(['rank','img_id']).iloc[:need].drop(columns='rank'))
    result=pd.concat(parts).sort_values('img_id')
    content=result.to_csv(index=False,lineterminator='\n').encode()
    expected='45cf4b65d45e7b2d02c8b0102f9c0d3704d89ee6d9101c843ee8058766efb4eb'
    if sha256(content).hexdigest()!=expected: raise ValueError('Rebuilt manifest differs from frozen B2 SHA-256')
    output.write_bytes(content)
    print('Verified B2:',len(result),'rows; SHA-256',expected)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('parent',type=Path); p.add_argument('output',type=Path)
    a=p.parse_args(); rebuild(a.parent,a.output)
