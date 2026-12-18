from experiment import *
import subprocess
def launch():
    minutes=float(os.environ['P8_MINUTES'])
    deadline=time.time()+60*minutes
    mode=os.environ.get('P8_MODE','train')
    check(mode in ('train','merge','check'),'mode')
    part=int(os.environ.get('P8_PART','0'))
    check(0<=part<=8,'part')
    get_vectors()
    print('P8',sig[:16],'| fixed-weight audit |',len(JOBS),'fits',flush=True)
    print((D/'diagnostics.json').read_text(),flush=True)
    if mode=='check':return
    restore()
    scope=JOBS if part==0 else JOBS[2*(part-1):2*part]
    todo=[j for j in scope if not result(j).exists()]
    todo.sort(key=lambda j:not checkpoint(j).exists())
    print('Queue',todo,flush=True)
    if mode=='merge' or not todo:
        check(state_files(),'No compatible P8 input. Attach previous output or select train.')
        pack()
        return
    check(minutes>=10,'budget too short')
    prepare()
    live={}
    try:
        while live or todo:
            for gpu,pair in list(live.items()):
                job,p=pair
                if p.poll() is not None:
                    del live[gpu]
                    check(p.returncode==0,'worker failed: '+job)
                    if not result(job).exists():todo=[]
            if time.time()+240>=deadline:todo=[]
            for gpu in (0,1):
                if gpu not in live and todo:
                    job=todo.pop(0)
                    print('GPU',gpu,job,flush=True)
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
                    live[gpu]=(job,subprocess.Popen([sys.executable,'-u',str(D/'train.py'),job,str(deadline)],env=env))
            if live:time.sleep(4)
    finally:
        for job,p in live.values():
            if p.poll() is None:p.terminate()
            p.wait()
        if state_files():pack()
    check(state_files(),'Budget exhausted during preparation. Increase session budget.')
if __name__=='__main__':launch()
