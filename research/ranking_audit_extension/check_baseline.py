"""Read-only audit of the two historical B2 control archives. No training."""
import hashlib, io, json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'revision_ot_diagnostics/incoming_zips'
PAPER=ROOT/'paper_ot_rank'
CFG=json.loads((HERE/'P1_protocol.json').read_text(encoding='utf8'))
TRAIN=CFG['train']
SEEDS=CFG['seeds']
FILES={'CE':'NICO_B2_P1_CE_results.zip','FastDRO':'NICO_B2_P0_ABC_FastDRO_results.zip'}

def require(condition,label):
    if not condition:
        raise ValueError(label)
def digest(b):
    return hashlib.sha256(b).hexdigest()
def read(z,n):
    return pd.read_csv(io.BytesIO(z.read(n)),float_precision='round_trip')

def audit():
    a=np.load(PAPER/'analysis/NICO_B2.npz',allow_pickle=False)
    scores=pd.read_csv(PAPER/'analysis/by_seed.csv')
    scores=scores[(scores.dataset=='NICO_B2') & (scores.split=='test') & (scores.metric=='WGA')]
    common={}
    records=[]
    for li,(loss,filename) in enumerate(FILES.items()):
        with ZipFile(SOURCE/filename) as z:
            require(z.testzip() is None,filename)
            env=json.loads(z.read('environment.json'))
            require(env['pretrained_sha256']==TRAIN['pretrained_sha256'],'initialization')
            require(env['fast_dro_rho']==TRAIN['losses'][loss],'loss')
            for name in ['b2_manifest.csv','b2_ot_scores.npz','scripts/fast_nicopp_facts_worker.py',
                         'scripts/fast_matrix_c_hard_worker.py','ot_reweight.py']:
                b=z.read('bundle/'+name)
                if name.endswith(('.csv','.py')):
                    b=b.replace(b'\r\n',b'\n')
                require(common.setdefault(name,digest(b))==digest(b),name)
            manifest=read(z,'bundle/b2_manifest.csv')
            require(manifest.img_id.is_unique and manifest.img_path.is_unique,'split identity')
            require(manifest.split_name.value_counts().to_dict()==dict(train=5400,val_ref=360,val_select=360,test=1800),'split')
            ref=manifest.query("split_name=='val_ref' and role=='C'")
            require(len(ref)==300 and ref.groupby('y').size().tolist()==[50]*6,'reference')
            test=manifest.query("split_name=='test'").sort_values('img_id')
            tr=manifest.query("split_name=='train'").set_index('img_id')
            require(test.groupby('group_id').size().tolist()==[50]*36,'test groups')
            f=np.load(io.BytesIO(z.read('bundle/assignments.npz')),allow_pickle=False)
            np.testing.assert_array_equal(f['group_id'],tr.loc[f['img_ids'],'group_id'])
            np.testing.assert_array_equal(f['group_id'],a['train_group'])
            np.testing.assert_array_equal(np.sort(f['img_ids']),np.sort(tr.index))
            for si,seed in enumerate(SEEDS):
                base=f'runs/B_s{seed}/'
                c=json.loads(z.read(base+'config.json'))
                for name in ['epochs','batch_size','lr','weight_decay','amp_fp16','augment_data']:
                    require(c[name]==TRAIN[name],name)
                require(c['seed']==seed and c['ot_summary']['mode']=='locked_assignment_B','arm/seed')
                require((c['fast_dro_rho'] or 0)==TRAIN['losses'][loss],'rho')
                order=f['B'+str(seed)]
                np.testing.assert_array_equal(np.sort(order),np.arange(5400))
                np.testing.assert_array_equal(f['group_id'][order],f['group_id'])
                p=f['p'][order]
                np.testing.assert_array_equal(p,a['p'][si,2])
                w=read(z,base+'sampling_probabilities.csv')
                np.testing.assert_array_equal(w.img_id,f['img_ids'])
                np.testing.assert_array_equal(w.group_id,f['group_id'])
                np.testing.assert_allclose(w.p,p,atol=1e-15,rtol=1e-10)
                v=read(z,base+'val.csv')
                np.testing.assert_array_equal(v.epoch,np.arange(100))
                best=v.sort_values(['val_wga','val_avg','epoch'],ascending=[False,False,True]).iloc[0]
                receipt=json.loads(z.read(base+'validation_complete.json'))
                require(receipt['epochs_completed']==100 and best.epoch==receipt['best_epoch'],'epoch')
                pred=read(z,base+'test_predictions.csv').sort_values('img_id')
                for col,src in [('img_id','img_id'),('group_id','group_id'),('y_true','y')]:
                    np.testing.assert_array_equal(pred[col],test[src])
                correct=pred.y_pred.eq(pred.y_true)
                np.testing.assert_array_equal(correct,pred.correct)
                aligned=pred.assign(ok=correct).sort_values(['group_id','img_id']).ok.to_numpy().reshape(36,50)
                np.testing.assert_array_equal(aligned,a['test'][li,si,2])
                wga=round(float(aligned.mean(1).min()*100),8)
                require(wga==scores.loc[(scores.seed==seed)&(scores.loss==loss),'B'].item(),'WGA')
                records.append(dict(loss=loss,seed=seed,arm='B_shared',test_wga=wga,
                    selected_epoch_zero_based=int(best.epoch),runtime_minutes=round(receipt['runtime_minutes'],3),
                    archived_p_sha256=digest(p.astype('<f8').tobytes()),max_abs_csv_error=float(abs(w.p-p).max()),
                    gpu=env['devices'][0],torch=env['torch'],cuda=env['cuda']))
    out=pd.DataFrame(records)
    if (HERE/'B_controls.csv').is_file():
        saved=pd.read_csv(HERE/'B_controls.csv',dtype={'cuda':str})
        pd.testing.assert_frame_equal(saved,out,check_exact=False,rtol=1e-12,atol=1e-24)
    return out

def check_files():
    matrix=pd.read_csv(HERE/'P1_matrix.csv')
    expected={(l,s,a) for l in FILES for s in SEEDS for a in CFG['arms']}
    require(set(zip(matrix.loss,matrix.seed,matrix.arm))==expected and len(matrix)==len(expected)==30,'matrix')
    require(matrix.job_id.is_unique and matrix.if_B_rerun.eq('train').all(),'job id')
    require((matrix.if_B_reused.eq('historical')==matrix.arm.eq('B_shared')).all(),'B reuse')
    require(matrix.groupby('part').size().to_dict()=={1:15,2:15},'parts 30')
    require(matrix[matrix.if_B_reused=='train'].groupby('part').size().to_dict()=={1:10,2:10},'parts 20')
    lock=HERE/'SHA256SUMS.txt'
    if lock.is_file():
        for s in lock.read_text(encoding='utf8').splitlines():
            h,n=s.split('  ',1)
            require(digest((ROOT/n).read_bytes())==h,'changed input: '+n)
    q=audit()
    print(q[['loss','seed','test_wga','runtime_minutes']].to_string(index=False))
    print('Historical controls verified. New worker, features and environment still require a preflight.')
if __name__=='__main__':
    check_files()

