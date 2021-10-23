#!/home/catskills/anaconda3/envs/nemo/bin/python

import os, sys
from tqdm.auto import tqdm
from glob import glob

language, phase, model  = sys.argv[1:]

study=f'{language}/{phase}/{model}'
scoring=f'scoring/{study}'
os.system(f'mkdir -p {scoring}')
stm_dir=f"stms/{language}/{phase}"
ctm_dir=f"ship/{study}"
ctms=list(sorted(glob(f"{ctm_dir}/*.ctm")))
for ctm_file in ctms:
    stm_file = f"{stm_dir}/{ctm_file.split('/')[-1][0:-4]}.stm"
    cmd=f'../SCTK/bin/sclite -r {stm_file} stm -h {ctm_file} ctm -F -D -O {scoring} -o sum rsum pralign prf -e utf-8'
    print(cmd)
    os.system(cmd)
