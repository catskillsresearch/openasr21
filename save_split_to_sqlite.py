import pandas as pd
from db import *

def save_split_to_sqlite(audio, sample_rate, artifact, text, start, end):
    language = 'farsi'
    challenge='openasr21'
    stage='../NIST'
    phase='build'
    recording=artifact['audio_filepath'].split('/')[-1][0:-4]
    afn = f"{recording}_split_{start}_{end}"
    activity='speech'
    n_seconds = (end-start)/sample_rate
    n_graphemes=len(text)
    n_words = len(text.split(' '))
    rows=[(language, 'build', afn, start, end, activity, 
             n_seconds, n_graphemes, n_words, text, sample_rate, audio)]
    columns = ['language', 'phase', 'recording', 'start', 'finish', 'activity', 'n_seconds', 'n_graphemes', 'n_words', 'txt', 'samplerate', 'wav']
    corpus = pd.DataFrame(rows, columns=columns)
    corpus.to_sql(name='corpus', con=db(), 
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
