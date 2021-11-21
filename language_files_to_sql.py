#!/home/catskills/anaconda3/envs/nemo/bin/python
# coding: utf-8

# ## Imports

# In[1]:


import sqlite3
import os, io
import librosa
import pandas as pd
from glob import glob
import numpy as np
import itertools


# ## SQLite3 Database Setup

# In[2]:


def adapt_array(arr):
    """
    http://stackoverflow.com/a/31312102/190597 (SoulNibbler)
    """
    out = io.BytesIO()
    np.save(out, arr)
    out.seek(0)
    return sqlite3.Binary(out.read())

def convert_array(text):
    out = io.BytesIO(text)
    out.seek(0)
    return np.load(out)


# Converts np.array to TEXT when inserting
sqlite3.register_adapter(np.ndarray, adapt_array)

# Converts TEXT to np.array when selecting
sqlite3.register_converter("arraytodb", convert_array)

dbfn = '../openasr21.db'
conn = sqlite3.connect(dbfn, detect_types=sqlite3.PARSE_DECLTYPES)
c=conn.cursor()


# ## Language files to SQL

# In[4]:


languages=['somali']
challenge='openasr21'
stage='../NIST'
phase='build'

rows = []

for language in languages:
    txt_fns=glob(f'{stage}/{challenge}_{language}/build/txt_split/*.txt')
    for txt_fn in txt_fns:
        with open(txt_fn, 'r', encoding='utf-8') as f:
            txt = f.read()
        activity = 'speech' if len(txt) else 'silence'
        info=txt_fn.split('/')[-1].split('.')[0].split('_')
        recording='_'.join(info[0:-2])
        start=int(info[-2])
        finish=int(info[-1])
        n_graphemes=len(txt)
        n_words = len(txt.split(' ')) if len(txt) else 0
        if activity == 'speech':
            audio_fn = txt_fn.replace('txt_split', 'wav_split').replace('.txt', '.wav')
        else:
            audio_fn = txt_fn.replace('txt_split', 'wav_split').replace('.txt', '.wav')
        audio,sr=librosa.load(audio_fn,sr=16000)
        n_seconds=float(finish-start)/sr
        row=(language, 'build', recording, start, finish, activity, n_seconds, n_graphemes, n_words, txt, sr, audio)
        rows.append(row)

rows.sort()

print(f'{len(rows)} {language} samples')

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

quit()

# ## Words and graphemes to SQL

# ### NIST source Farsi and Somali

foo=pd.read_sql("select txt from corpus where language='farsi'", conn)
nist_farsi_werds = set(itertools.chain(*[x.split(' ') for x in foo.txt.values]))
nist_farsi_words = [('farsi', x, 'NIST') for x in nist_farsi_werds]

foo=pd.read_sql("select txt from corpus where language='somali'", conn)
nist_somali_werds = set(itertools.chain(*[x.split(' ') for x in foo.txt.values]))
nist_somali_words = [('somali', x, 'NIST') for x in nist_somali_werds]

# ### Github source Farsi

source='https://github.com/reza1615/PersianOcr'

fn='../../PersianOcr/Persian Words/total.txt'
with open(fn, 'r', encoding='utf-8') as f:
    persian_werds=f.read().split(' ')

persian_werds=set(persian_werds)
len(persian_werds)
persian_werds = persian_werds.difference(nist_farsi_werds)
persian_farsi_words = [('farsi', x, source) for x in persian_werds]

# ### Github source Somali

source='https://github.com/apjama/Somali_NLP_data'

fn='/home/catskills/Desktop/Somali_NLP_data/hadrawi/hadrawi-frequency.csv'

hadrawi=pd.read_csv(fn).fillna('nan')
hadrawi=hadrawi['words'].values.tolist()
hadrawi_werds = set([x for x in hadrawi if x[0] not in '0123456789'])
hadrawi_werds = hadrawi_werds.difference(nist_somali_werds)
hadrawi_somali_words = [('somali', x, source) for x in hadrawi_werds]

words = [xyz for xyz 
         in nist_farsi_words + persian_farsi_words + \
            nist_somali_words + hadrawi_somali_words if len(xyz[1]) > 0]
words.sort()
words=pd.DataFrame(words, columns=['language', 'word', 'source'])
words.to_sql(name='words', con=conn, 
              if_exists='replace', 
              index = False, 
              dtype={'language': 'text', 
                     'source': 'text',
                     'word': 'text'})


# ## Graphemes to SQL

foo=pd.read_sql("select txt from corpus where language='somali'", conn)
somali_graphemes = set(''.join(foo.values[:,0].tolist()))
somali_graphemes = [('somali', x) for x in somali_graphemes]

graphemes=farsi_graphemes+somali_graphemes
graphemes.sort()
graphemes=pd.DataFrame(graphemes, columns=['language', 'grapheme'])
graphemes.to_sql(name='graphemes', con=conn, 
              if_exists='replace', 
              index = False, 
              dtype={'language': 'text', 
                     'grapheme': 'text'})


