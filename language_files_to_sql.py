#!/usr/bin/env python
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


languages=['farsi']
challenge='openasr21'
stage='../NIST'
phase='build'


# In[5]:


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
            audio_fn = txt_fn.replace('txt_split', 'silence').replace('.txt', '.wav')
        audio,sr=librosa.load(audio_fn,sr=16000)
        n_seconds=float(finish-start)/sr
        row=(language, 'build', recording, start, finish, activity, n_seconds, n_graphemes, n_words, txt, sr, audio)
        rows.append(row)

rows.sort()

columns = ['language', 'phase', 'recording', 'start', 'finish', 'activity', 'n_seconds', 'n_graphemes', 'n_words', 'txt', 'samplerate', 'wav']

corpus = pd.DataFrame(rows, columns=columns)

corpus.to_sql(name='corpus', con=conn, 
              if_exists='replace', 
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


# ## Words and graphemes to SQL

# ### NIST source Farsi and Somali

# In[87]:


foo=pd.read_sql("select txt from corpus where language='farsi'", conn)
nist_farsi_werds = set(itertools.chain(*[x.split(' ') for x in foo.txt.values]))
nist_farsi_words = [('farsi', x, 'NIST') for x in nist_farsi_werds]


# In[88]:


foo=pd.read_sql("select txt from corpus where language='somali'", conn)
nist_somali_werds = set(itertools.chain(*[x.split(' ') for x in foo.txt.values]))
nist_somali_words = [('somali', x, 'NIST') for x in nist_somali_werds]


# ### Github source Farsi

# In[77]:


source='https://github.com/reza1615/PersianOcr'


# In[78]:


fn='../../PersianOcr/Persian Words/total.txt'


# In[89]:


with open(fn, 'r', encoding='utf-8') as f:
    persian_werds=f.read().split(' ')


# In[90]:


persian_werds=set(persian_werds)
len(persian_werds)


# In[91]:


persian_werds = persian_werds.difference(nist_farsi_werds)


# In[92]:


len(persian_werds)


# In[93]:


persian_farsi_words = [('farsi', x, source) for x in persian_werds]


# ### Github source Somali

# In[130]:


source='https://github.com/apjama/Somali_NLP_data'


# In[99]:


fn='/home/catskills/Desktop/Somali_NLP_data/hadrawi/hadrawi-frequency.csv'


# In[124]:


hadrawi=pd.read_csv(fn).fillna('nan')


# In[125]:


hadrawi=hadrawi['words'].values.tolist()


# In[126]:


hadrawi_werds = set([x for x in hadrawi if x[0] not in '0123456789'])


# In[127]:


len(hadrawi_werds)


# In[128]:


hadrawi_werds = hadrawi_werds.difference(nist_somali_werds)


# In[129]:


len(hadrawi_werds)


# In[131]:


hadrawi_somali_words = [('somali', x, source) for x in hadrawi_werds]


# ### Send all to SQLITE

# In[134]:


words = [xyz for xyz 
         in nist_farsi_words + persian_farsi_words + \
            nist_somali_words + hadrawi_somali_words if len(xyz[1]) > 0]
words.sort()


# In[135]:


words=pd.DataFrame(words, columns=['language', 'word', 'source'])


# In[136]:


words.to_sql(name='words', con=conn, 
              if_exists='replace', 
              index = False, 
              dtype={'language': 'text', 
                     'source': 'text',
                     'word': 'text'})


# ## Graphemes to SQL

# In[137]:


foo=pd.read_sql("select txt from corpus where language='farsi'", conn)
farsi_graphemes = set(''.join(foo.values[:,0].tolist()))
farsi_graphemes = [('farsi', x) for x in farsi_graphemes]


# In[138]:


foo=pd.read_sql("select txt from corpus where language='somali'", conn)
somali_graphemes = set(''.join(foo.values[:,0].tolist()))
somali_graphemes = [('somali', x) for x in somali_graphemes]


# In[139]:


graphemes=farsi_graphemes+somali_graphemes


# In[140]:


graphemes.sort()


# In[141]:


graphemes=pd.DataFrame(graphemes, columns=['language', 'grapheme'])


# In[142]:


graphemes.to_sql(name='graphemes', con=conn, 
              if_exists='replace', 
              index = False, 
              dtype={'language': 'text', 
                     'grapheme': 'text'})


# ## Database queries

# #### Distribution of word counts

# In[10]:


foo=pd.read_sql("select n_words, count(*) from corpus where language='farsi' group by n_words", conn)


# In[11]:


foo


# #### Play a single speech sample

# In[12]:


import IPython


# In[13]:


foo=pd.read_sql('select wav from corpus where start=381840 and finish=564560', conn)


# In[14]:


IPython.display.Audio(foo.values[0,0], rate=16000)


# 

# #### Max and min speech lengths in seconds

# In[23]:


foo=pd.read_sql("select language, max(n_seconds), min(n_seconds) from corpus where activity = 'speech' group by language", conn)


# In[24]:


foo


# #### Audio of longest speech in Farsi

# In[27]:


foo=pd.read_sql('select * from corpus where n_seconds = 34.68', conn)
foo


# #### Audio of longest speech in Somali

# In[28]:


foo=pd.read_sql('select * from corpus where n_seconds = 45.58', conn)
foo


# In[26]:


IPython.display.Audio(foo.values[0,-1], rate=16000)


# 
