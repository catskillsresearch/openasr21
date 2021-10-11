#!/home/catskills/anaconda3/envs/nemo/bin/python
# coding: utf-8

import quiet_nemo
import nemo
import nemo.collections.asr as nemo_asr
from glob import glob
import pandas as pd
import os, sys
from tqdm.auto import tqdm
from segment_audio_on_silence import segment_audio_on_silence

mfn='nemo_experiments/MarbleNet-3x2x64/2021-10-04_16-07-50/checkpoints/MarbleNet-3x2x64.nemo'
vad_model = nemo_asr.models.EncDecClassificationModel.restore_from(mfn)

challenge='openasr21'
language='farsi'
model=6500
maxduration=12
stage='../NIST'
samplerate=16000
phase = sys.argv[1]
segment_dir=f'{stage}/{challenge}_{language}/{phase}/segments'
wav_dir=f'{stage}/{challenge}_{language}/{phase}/wav'
os.makedirs(segment_dir,exist_ok=True)
recordings=glob(f'{wav_dir}/*.wav')
for wave_file in reversed(recordings):
    segment_file=wave_file.replace('/wav/','/segments/').replace('.wav','.csv')
    if os.path.exists(segment_file):
        print('already done', segment_file)
        continue
    segments=segment_audio_on_silence(vad_model, wave_file, samplerate, maxduration)
    df = pd.DataFrame(segments, columns=['start', 'end'])
    df.to_csv(segment_file, index=False)
    print('saved', segment_file)
