#!/home/catskills/anaconda3/envs/nemo/bin/python
# coding: utf-8

import nemo.collections.asr as nemo_asr
from nemo.collections.asr.metrics.wer import WER, word_error_rate
from omegaconf import OmegaConf
from glob import glob
from db import db
import pandas as pd
import sys, json

best_epoch, language = sys.argv[1:]

fn = glob(f'../experiments/{language}/*/{language}-EncDecCTCModelBPE-spe-bpe-1024-lesson_{best_epoch}.yaml')[0]
cfg = OmegaConf.load(fn)
asr_model = nemo_asr.models.EncDecCTCModelBPE.restore_from(cfg.catskills.model_fn);
manifest_fn = asr_model.cfg.train_ds.manifest_filepath.replace('train_','')

with open(manifest_fn, 'r', encoding='utf-8') as in_reader:
    corpus = [json.loads(line) for line in in_reader]

audio_fns = [rec['audio_filepath'] for rec in corpus]

platinum=asr_model.transcribe(paths2audio_files=audio_fns,batch_size=256)

def word_length(x):
    return len(x.split(' '))

columns = ['language', 'lesson', 'audio_filepath',
           'gold', 'n_words_gold', 'n_graphemes_gold', 'n_seconds_gold',
           'pred', 'n_words_pred', 'n_graphemes_pred',
           'wer']
results = [(
          language,
          best_epoch,
          corp['audio_filepath'],

          corp['text'], 
          word_length(corp['text']), 
          len(corp['text']),
          corp['duration'], 

          hypo, 
          word_length(corp['text']), 
          len(hypo),

          word_error_rate(hypotheses=[hypo], references=[corp['text']], use_cer=False))
          for corp, hypo in zip(corpus, platinum)]

performance = pd.DataFrame(results)
performance.columns = columns

performance.to_sql(name='performance', con=db(),
                   if_exists='replace',
                   index = False,
                   dtype = {'language': 'text',
                            'lesson': 'integer',
                            'audio_filepath': 'text',
                            'gold': 'text',
                            'n_words_gold': 'integer',
                            'n_graphemes_gold': 'integer',
                            'n_seconds_gold': 'real',
                            'pred': 'text',
                            'n_words_pred': 'integer',
                            'n_graphemes_pred': 'integer',
                            'wer': 'real'})
