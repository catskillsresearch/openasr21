#!/usr/bin/env python
# coding: utf-8

# In[1]:


import nemo.collections.asr as nemo_asr
from plotly import graph_objects as go
import ipywidgets
import ctc_decoders
import numpy as np
import librosa
from IPython.display import Audio, display
from get_prediction import get_prediction
from nemo.collections.asr.metrics.wer import word_error_rate
import pandas as pd
from clr import clr


# In[2]:


mfn='../experiments/farsi/2021-09-04_010/farsi-EncDecCTCModelBPE-spe-bpe-1024-lesson_10276.nemo'
asr_model = nemo_asr.models.EncDecCTCModelBPE.restore_from(mfn)
asr_model = asr_model.to('cuda')


# In[3]:


recording='MATERIAL_OP2-3S-BUILD_14820_20170617_202735_inLine'
AUDIO_FILENAME =  f'../NIST/openasr21_farsi/build/wav/{recording}.wav'
signal, sample_rate = librosa.load(AUDIO_FILENAME, sr=None)


# In[25]:


preds, idx_to_label, decoded_prediction, decoded_index, hypothesis_text = get_prediction(asr_model, AUDIO_FILENAME)
clr()
hp2='&'.join(idx_to_label[decoded_prediction]).replace('&##','').replace('&',' ')
starts=np.hstack([decoded_index*.01, [signal.shape[0]/16000]])
start_end=np.vstack([starts[0:-1], starts[1:]]).T
tokens=idx_to_label[decoded_prediction]


# In[43]:


rec=recording.replace('_inLine', '').replace('_outLine', '')
channel = '1' if '_inLine' in recording else '2'
rec_chan=f'{rec}_{channel}'


# In[44]:


n = len(tokens)
final=[]
i = 0
while i < n:
    text1 = tokens[i]
    start1, end1 = start_end[i]
    if i < n-1:
        j=i+1
        while j < n:
            start2, end2 = start_end[j]
            text2 = tokens[j]
            if text2[0:2]=='##':
                text1 = f'{text1}{text2[2:]}'
                end1 = end2
                j=j+1
            else:
                break
        i = j
    else:
        i=i+1
    final.append([rec, channel, rec_chan, start1, end1, text1])


# In[45]:


stm_columns=['recording', 'channel', 'rec_chan', 'start', 'end', 'text']


# In[46]:


df=pd.DataFrame(final, columns=stm_columns)


# In[47]:


df


# In[29]:


hp2=' '.join(df.text.values)


# In[31]:


recording


# In[38]:


stm_fn=f'stms/farsi/build/{recording}.stm'
stm=pd.read_csv(stm_fn, delimiter='\t', header=None).dropna()
stm.columns=stm_columns
stm


# In[51]:


gold=' '.join(stm['text'].values).replace('(<hes>)','')


# In[52]:


wer = word_error_rate(hypotheses=[hypothesis_text], references=[gold])
f"WER: {round(wer*100,2)}%"

