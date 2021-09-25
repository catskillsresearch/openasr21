#!/home/catskills/anaconda3/envs/nemo/bin/python

from glob import glob
from omegaconf import OmegaConf
from praml import praml
from salient import salient
import pandas as pd
from db import db

experiments = [OmegaConf.load(x) for x in glob('../experiments/farsi/*/*lesson_*.yaml')]

S = list(sorted([x for x in [salient(cfg) for cfg in experiments] if x]))

experiment = pd.DataFrame(S, 
            columns=['language', 
                     'lesson', 'batch_size', 'max_epochs', 'lr',
                     'validation_wer', 'train_wer',
                     'min_duration', 'max_duration', 'min_words', 'max_words','min_graphemes', 'max_graphemes',
                     'n_manifest', 'n_train', 'n_validation'])

experiment.to_sql(name='experiment', con=db(),
                  if_exists='replace', 
                  index = False, 
                  dtype={'language': 'text',
                         'lesson': 'integer',
                         'batch_size': 'integer',
                         'max_epochs': 'integer',
                         'lr': 'real',
                         'validation_wer': 'real',
                         'train_wer': 'real',
                         'min_duration': 'real', 
                         'max_duration': 'real',
                         'min_words': 'integer', 
                         'max_words': 'integer',
                         'min_graphemes': 'integer', 
                         'max_graphemes': 'integer',
                         'n_manifest': 'integer',
                         'n_train': 'integer',
                         'n_validation': 'integer'})
