#!/home/catskills/anaconda3/envs/nemo/bin/python

import quiet_nemo
import nemo
import nemo.collections.asr as nemo_asr
from glob import glob
from omegaconf import OmegaConf
import pandas as pd
import os
import pickle
from transcribe import transcribe
import librosa
import sys
from tqdm.auto import tqdm
from functools import partialmethod
from coalesce_regions import coalesce_regions

tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)

stage, samplerate, challenge, language, phase, model, maxduration  = sys.argv[1:]
samplerate = int(samplerate)
maxduration=float(maxduration)
tdir= f'pred/{language}/{phase}/{model}'
os.system(f'mkdir -p {tdir}')
fn = glob(f'../experiments/{language}/*/{language}-EncDecCTCModelBPE-spe-bpe-1024-lesson_{model}.yaml')[0]
cfg = OmegaConf.load(fn)
asr_model = nemo_asr.models.EncDecCTCModelBPE.restore_from(cfg.catskills.model_fn);
wave_dir=f'{stage}/{challenge}_{language}/{phase}/wav'
wave_files = glob(f"{wave_dir}/*.wav")
for i, wave_file in enumerate(wave_files):
    print(wave_file)
    transcription_file = f"{tdir}/{wave_file.split('/')[-1].replace('.wav', '.pkl')}"
    if os.path.exists(transcription_file):
        print("exists", transcription_file)
        continue
    
    segment_file=wave_file.replace('/wav/','/segments/').replace('.wav','.csv')
    regions=pd.read_csv(segment_file).values
    segments = coalesce_regions(regions, maxduration)
    audio, sample_rate = librosa.load(wave_file, sr=samplerate)
    transcript=[]
    for start,end in segments:
        i_start = int(start*samplerate)
        i_end = int(end*samplerate)
        clip_audio=audio[i_start:i_end]
        try:
            prediction=transcribe(samplerate, asr_model, clip_audio)
            if prediction:
                transcript.append((start, end, prediction))
        except:
            print("ERROR", wave_file, start, end)
    with open(transcription_file, 'wb') as f:
        pickle.dump(transcript, f)
    print(f"[{i}] saved {transcription_file} phrases {len(transcript)} segments {len(regions)} coalesced {len(segments)}")
