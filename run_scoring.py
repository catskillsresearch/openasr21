#!/home/catskills/anaconda3/envs/nemo/bin/python

import os, sys
from tqdm.auto import tqdm
from glob import glob

stage, samplerate, challenge, language, phase, model, release, maxduration  = sys.argv[1:]

scoring=f'scoring/{language}/{phase}/{model}'
os.system(f'mkdir -p {scoring}')
stm_dir=f"stms/{language}/{phase}"
ctm_dir=f"ship/{language}/{phase}/{release}"
stms=list(sorted(glob(f"{stm_dir}/*.stm")))
ctms=list(sorted(glob(f"{ctm_dir}/*.ctm")))
for i, (ref_file, ctm_file) in enumerate(zip(stms, ctms)):
    cmd=f'../SCTK/bin/sclite -r {ref_file} stm -h {ctm_file} ctm -F -D -O {scoring} -o sum rsum pralign prf -e utf-8'
    print(cmd)
    os.system(cmd)
