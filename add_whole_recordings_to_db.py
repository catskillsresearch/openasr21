#!/home/catskills/anaconda3/envs/nemo/bin/python
# -*-coding:Utf-8 -*

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from glob import glob
import librosa

from db import db
conn=db()

challenge='openasr21'
language='somali'
model=915
stage='../NIST'
phase='build'
samplerate=16000

wave_dir=f'{stage}/{challenge}_{language}/{phase}/wav'
wave_files = glob(f"{wave_dir}/*.wav")

stm_columns = ['recording', 'channel', 'rec_chan', 'start', 'end', 'text']

rows=[]

for audio_fn in wave_files:
    recording = audio_fn.split('/')[-1][0:-4]    
    stms_fn=f'stms/{language}/{phase}/{recording}.stm'
    stm=pd.read_csv(stms_fn, delimiter='\t', header=None, names=stm_columns).dropna()
    txt=' '.join(stm['text'].values).replace('(<hes>)','')
    audio, sr = librosa.load(audio_fn, sr=16000)    
    activity = 'speech'
    start = 0
    finish = audio.shape[0]
    n_graphemes=len(txt)
    n_words = len(txt.split(' ')) if len(txt) else 0
    n_seconds=float(finish-start)/sr
    row=(language, 'build', recording, start, finish, activity, n_seconds, n_graphemes, n_words, txt, sr, audio)
    rows.append(row)

rows.sort()

columns = ['language', 'phase', 'recording', 'start', 'finish', 'activity', 'n_seconds', 'n_graphemes', 'n_words', 'txt', 'samplerate', 'wav']

corpus = pd.DataFrame(rows, columns=columns)

corpus.to_sql(name='corpus', con=conn, 
              if_exists='append', 
              index = False, 
              dtype={'language': 'text', 
                     'phase': 'text', 
                     'recording': 'text', 
                     'start': 'integer', 
                     'finish': 'integer', 
                     'activity': 'text', 
                     'n_seconds': 'real',
                     'n_graphemes': 'integer',
                     'n_words': 'integer',
                     'txt': 'text', 
                     'samplerate': 'integer', 
                     'wav': 'arraytodb'})

len(rows)

corpus[['recording', 'n_seconds']]

corpus.n_seconds.values.min()
