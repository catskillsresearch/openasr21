#!/home/catskills/anaconda3/envs/nemo/bin/python

from tqdm.auto import tqdm
from glob import glob
from pload import pload
import sys, os, tarfile
from glob import glob
from pathlib import Path
from datetime import datetime
import numpy as np

np.seterr(all='raise')

def toqenize(pred):
    return pred.strip().split(' ')

def fixup(fn):
    return ('_'.join(fn.split('/')[-1].split('_')))[0:-4]
    
def pred_pickles_to_shipper(stage, samplerate, challenge, language, phase, model, maxduration, segmentation_method):
    study=f'{language}/{phase}/{model}/{segmentation_method}'
    pdir=f'pred/{study}'
    tfns=glob(f'{pdir}/*.pkl')
    if not tfns:
        print(f"ERROR: No translations in {pdir}")
        return
    results=[(fixup(fn), pload(fn)) for fn in tfns]
    stms={fixup(fn):[] for fn in tfns}
    for fn,transcription in tqdm(results):
        chnl='1' if '_in' in fn else '2'
        key=fn.split('_')
        ctm=fn
        F='_'.join(key[0:-1])
        channel=key[-1]
        transcription = list(sorted(transcription))
        for tstart, tend, pred in transcription:
            pred=pred.strip()
            if len(pred)==0:
                continue
            tbeg=tstart
            tdur=(tend-tstart)
            row = (F, chnl, f"{F}_{chnl}", tstart, tend, pred)
            stms[ctm].append(row)

    shipping_dir=f'ship/{study}'
    os.system(f'mkdir -p {shipping_dir}')
    timestamp=datetime.today().strftime('%Y%m%d_%H%M')
    stm_dir=f'stm/{study}'
    os.makedirs(stm_dir, exist_ok=True)
    for stm in stms:
        fn=f'{stm_dir}/{stm}.stm'
        with open(fn,'wt', encoding='utf-8') as f:
           for row in stms[stm]:
               line='\t'.join([str(x) for x in row])
               f.write(f"{line}\n")
        print('saved', fn)
        cmd = f"OpenASR_generate_ctm_file.py -f {fn} -o {shipping_dir}"
        print(cmd)
        os.system(cmd)
    os.chdir(shipping_dir)
    tar_fn=f'../../../catskills_{challenge}_{language}_{phase}_{model}_{maxduration}_{segmentation_method}.tgz'
    with tarfile.open(tar_fn, "w:gz") as tar: 
        for fn in glob('*.ctm'): 
            tar.add(fn)
    os.chdir('../../../..')
    print('saved', tar_fn)

if __name__=="__main__":
    import sys
    stage, samplerate, challenge, language, phase, model, maxduration, segmentation_method  = sys.argv[1:]
    samplerate = int(samplerate)
    max_duration=float(maxduration)
    pred_pickles_to_shipper(stage, samplerate, challenge, language, phase, model, maxduration, segmentation_method)
