import sys, tempfile, io, json, pathlib, contextlib, types, shutil
from pathlib import Path
D=Path(__file__).resolve().parent
path=D.parents[2]/'notebooks'/'NICO_LAVA_ABF_5seeds_2xT4_AutoResume.ipynb'
nb=json.loads(path.read_text('utf8'))
assert nb['nbformat']==4 and len(set(c['id'] for c in nb['cells']))==len(nb['cells'])
code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
assert len(code)==6
for i,s in enumerate(code):compile(s,str(i),'exec')
with tempfile.TemporaryDirectory(dir=D) as t:
    tmp=Path(t)
    (tmp/'working').mkdir();(tmp/'input').mkdir()
    ns={'display':lambda *_:None,'FileLink':str}
    exec(code[0].replace('/kaggle/',tmp.as_posix()+'/').replace('from IPython.display import display, FileLink',''),ns)
    exec(code[1],ns);exec(code[2],ns)
    src=ns['src']
    for f in (D/'payload').iterdir():
        if f.is_file():assert (src/f.name).read_bytes()==f.read_bytes()
    root=ns['root'];root.mkdir()
    (root/'run_lock.json').write_text(json.dumps({'bundle':ns['token']}))
    f=root/'A_41001';f.mkdir()
    (f/'resume.pt').write_bytes(b'sentinel');(f/'previous.pt').write_bytes(b'older')
    exec(code[5],ns)
    shutil.copyfile(tmp/'working'/'NICO_LAVA_resume.zip',tmp/'input'/'NICO_LAVA_resume.zip')
    exec(code[3].replace("run('prepare')",''),ns)
    assert (Path(ns['env']['LAVA_ARCHIVE_ROOT'])/'A_41001'/'resume.pt').read_bytes()==b'sentinel'
    assert (Path(ns['env']['LAVA_ARCHIVE_ROOT'])/'A_41001'/'previous.pt').read_bytes()==b'older'
    # Isolated two subprocesses and correct GPU visibility, no real training.
    ns['cmd']=lambda mode,lane:[sys.executable,'-c','import os; assert os.environ["CUDA_VISIBLE_DEVICES"]=="'+str(lane)+'"']
    exec(code[4],ns)
    print('Notebook archive + worker launcher OK')
