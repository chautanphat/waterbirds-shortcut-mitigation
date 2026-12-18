"""Two independent Kaggle jobs. Only K is trainable. No within-seed concurrency."""
import os,sys,time,subprocess,json
from pathlib import Path
import followup as f

def scope(part):
    return {1:f.ks[:3],2:f.ks[3:]}[part]

def plan(part,progress,done):
    jobs=scope(part)
    a,b,c=f.ks[:3]
    steps=[(a,300),(b,150),(c,300),(b,300)] if part==1 else [(j,300) for j in jobs]
    # A saved epoch 300 still needs test predictions if its JSON is absent.
    return [(j,k) for j,k in steps if j not in done and (k==300 or progress[j]<k)]

def dispatch(queue,deadline,start,read_epoch,finished,clock=time.time,sleep=time.sleep):
    active={}
    try:
        while queue or active:
            for gpu,(job,last,proc) in list(active.items()):
                status=proc.poll()
                if status is None:continue
                del active[gpu]
                if status:raise RuntimeError(f'{job} exited with code {status}')
                if last<300:
                    if read_epoch(job)!=last:queue.clear()
                elif not finished(job):queue.clear()
            if clock()+240>=deadline:queue.clear()
            for gpu in (0,1):
                if gpu in active:continue
                busy={v[0] for v in active.values()}
                pos=next((i for i,(j,_) in enumerate(queue) if j not in busy),None)
                if pos is None:continue
                j,k=queue.pop(pos)
                active[gpu]=(j,k,start(gpu,j,k))
            if active:sleep(3)
    finally:
        for j,k,p in active.values():
            if p.poll() is None:p.terminate()
            p.wait()

def main():
    part=int(os.environ['SPLIT_PART'])
    mode=os.environ['SPLIT_MODE']
    assert mode in {'train','merge','check'}
    deadline=float(os.environ['SPLIT_END'])
    progress=f.restore_all()
    done={j for j in f.abf+f.ks if f.result(j).is_file()}
    queue=plan(part,progress,done)
    print('Completed A/B/F',len(done.intersection(f.abf)),'of 15. K epochs:',{j:progress[j] for j in f.ks},flush=True)
    if mode=='merge':
        missing=sorted(set(f.abf+f.ks)-done)
        if missing:raise RuntimeError(f'Attach the completed P0 and both P1 Waterbirds outputs. Missing {missing}')
        print('Final Waterbirds report:',f.pack_all(),flush=True)
        return
    print('Waterbirds tasks (job, stop epoch):',queue,flush=True)
    if mode=='check':return
    def start(gpu,j,k):
        print('T4',gpu,j,'through epoch',k,flush=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),SPLIT_LIMIT=str(k))
        return subprocess.Popen([sys.executable,'-u',str(f.D/'split_driver.py'),j],env=env)
    def read_epoch(j):
        x=f.loadpt(f.checkpoint(j))
        f.validate(x,j,False)
        return x['epoch']
    if queue and time.time()+240<deadline:
        assert f.torch.cuda.device_count()==2 and all('T4' in f.torch.cuda.get_device_name(i) for i in range(2)), 'Select Kaggle T4 x2'
        f.prepare()
    try:
        dispatch(queue,deadline,start,read_epoch,lambda j:f.result(j).is_file())
    finally:
        path=f.pack_all()
        complete=all(f.result(j).is_file() for j in scope(part))
        if path.name!='P11_WB_ABFK_results.zip':
            name='K' if complete else 'resume'
            path=path.replace(f.W/f'P11_WB_Part{part}_{name}.zip')
        print('Saved',path,flush=True)
        if not complete:print('Partial Waterbirds output. Save Output and reattach to the same notebook.',flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:
        j=sys.argv[1]
        assert j in scope(int(os.environ['SPLIT_PART']))
        limit=int(os.environ['SPLIT_LIMIT'])
        assert limit==300 or (j==f.ks[1] and limit==150)
        f.configure(j)
        import scheduled_train
        assert scheduled_train.sig==f.EXT and j in scheduled_train.JOBS
        scheduled_train.train(j,float(os.environ['SPLIT_END']))
    else:main()
