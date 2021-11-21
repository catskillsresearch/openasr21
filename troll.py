#!/home/catskills/anaconda3/envs/nemo/bin/python

import quiet_nemo
import nemo
import nemo.collections.asr as nemo_asr
from asr_with_timecode import asr_with_timecode
import sys, tarfile, os
from glob import glob
    
stage, samplerate, challenge, language, phase  = sys.argv[1:]

mfns=glob(f'../experiments/{language}/3100_subwords/ContextNet5x1-lesson_*.nemo') + glob(f'nemo_experiments_{language}/*.nemo')

print(len(mfns), 'models')

samplerate = int(samplerate)
wave_file=glob(f'../NIST/openasr21_{language}/{phase}/wav/*.wav')[0]

print('wave_file', wave_file)

study=f'{language}/{phase}/ALL'
stm_dir=f'stm/{study}'
shipping_dir=f'ship/{study}'
os.system(f'mkdir -p {stm_dir} {shipping_dir}')

for mfn in mfns:
    try:
        asr_model = nemo_asr.models.EncDecCTCModelBPE.restore_from(mfn)
        asr_model = asr_model.to('cuda')
        asr_with_timecode(asr_model, wave_file, stm_dir, shipping_dir, phase, mfn, language, True)
    except:
        print('FAILED', mfn)

