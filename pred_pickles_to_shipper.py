from tqdm.auto import tqdm
from Cfg import Cfg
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
    return ('_'.join(fn.split('/')[-1].split('_')[2:]))[0:-4]
    
def pred_pickles_to_shipper(stage, samplerate, challenge, language, phase, model, release, maxduration):
    C = Cfg(stage, samplerate, challenge, language, phase, model, release, maxduration)
    pdir=f'pred/{language}/{phase}/{release}'
    tfns=glob(f'{pdir}/*.pkl')
    if not tfns:
        print(f"ERROR: No translations in {pdir}")
        return
    results=[(fixup(fn), pload(fn)) for fn in tfns]
    ctms={fixup(fn):[] for fn in tfns}
    for fn,transcription in tqdm(results):
        key=fn.split('_')
        ctm=fn
        F='_'.join(key[0:-1])
        channel=key[-1]
        for tstart, tend, pred in list(sorted(transcription)):
            pred=pred.strip()
            if len(pred)==0:
                continue
            tbeg=tstart
            tdur=(tend-tstart)
            chnl='1' if channel=='inLine' else '2'
            tokens=pred.split(' ')
            n_tokens=len(tokens)
            token_lengths=np.array([len(token) for token in tokens])
            sum_token_lengths=token_lengths.sum()
            token_weights=token_lengths/sum_token_lengths
            dt=tdur*token_weights
            ends = tdur*np.cumsum(token_weights)
            tgrid=(ends-ends[0])+tbeg
            token_tstart=list(zip(tokens,tgrid))
            if ctms[ctm]:
                start_from = ctms[ctm][-1][2]
            for token, tstart, dt in zip(tokens,tgrid,dt):
                if token and token[0] not in ['(', '<']:
                    row=(F,chnl,tstart,dt,token)
                    ctms[ctm].append(row)

    for ctm in ctms:
       ctms[ctm].sort()
    shipping_dir=f'ship/{C.language}/{C.phase}/{C.release}'
    os.system(f'mkdir -p {shipping_dir}')
    timestamp=datetime.today().strftime('%Y%m%d_%H%M')
    for ctm in ctms:
       fn=f'{shipping_dir}/{ctm}.ctm'
       with open(fn,'wt', encoding='utf-8') as f:
           for row in ctms[ctm]:
               line='\t'.join([str(x) for x in row])
               f.write(f"{line}\n")
    os.chdir(shipping_dir)
    tar_fn=f'../../../catskills_{challenge}_{language}_{phase}_{model}_{maxduration}.tgz'
    with tarfile.open(tar_fn, "w:gz") as tar: 
        for fn in glob('*.ctm'): 
            tar.add(fn)
    os.chdir('../../../..')
    print('wrote', tar_fn)

    print("Saving STMs")
    stm_dir=f'stm/{C.language}/{C.phase}/{C.release}'
    os.system(f'mkdir -p {stm_dir}')
    for ctm in ctms:
        fn=f'{stm_dir}/{ctm}.stm'
        with open(fn,'wt', encoding='utf-8') as f:
            for row in ctms[ctm]:
                line='\t'.join([str(x) for x in row])
                f.write(f"{line}\n")
        print('wrote', fn)

if __name__=="__main__":
    import sys
    stage, samplerate, challenge, language, phase, model, release, maxduration  = sys.argv[1:]
    samplerate = int(samplerate)
    max_duration=float(maxduration)
    pred_pickles_to_shipper(stage, samplerate, challenge, language, phase, model, release, maxduration)
