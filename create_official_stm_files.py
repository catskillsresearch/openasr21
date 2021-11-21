#!/home/catskills/anaconda3/envs/nemo/bin/python
# -*-coding:Utf-8 -*

from glob import glob
language='somali'
phase='dev'
challenge='openasr21'
stage=f'../NIST/{challenge}_{language}/{phase}'
fns = glob(f'{stage}/transcription/*.txt')

import os
tmp = f'stms/{language}/{phase}'

for fn in fns:
    print(fn)
    channel = '1' if '_in' in fn else '2'
    os.system(f'OpenASR_convert_reference_transcript.py -l {language} -i {fn} -c {channel} -o {tmp}')
