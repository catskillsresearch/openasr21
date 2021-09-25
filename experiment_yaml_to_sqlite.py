#!/home/catskills/anaconda3/envs/nemo/bin/python

from glob import glob
from omegaconf import OmegaConf
from salient import salient
import os
import pandas as pd
from db import db

efns = glob('../experiments/farsi/*/*lesson_*.yaml')
experiments = [OmegaConf.load(x) for x in efns]

def get_lesson(experiment):
    try:
        return experiment.catskills.training_sample.lesson
    except:
        try:
            return experiment.catskills.lesson.lesson
        except:
            return experiment.catskills.lesson

experiments = sorted(experiments, key = get_lesson)

e1=experiments[0]
e1.catskills.training_start_time = os.path.getmtime(e1.catskills.model_fn)-600
e1.catskills.training_end_time = os.path.getmtime(e1.catskills.model_fn)
for i in range(1,len(experiments)):
    e0=experiments[i-1]
    e1=experiments[i]
    e1.catskills.training_start_time = os.path.getmtime(e0.catskills.model_fn)
    e1.catskills.training_end_time = os.path.getmtime(e1.catskills.model_fn)

S = [x for x in [salient(cfg) for cfg in experiments] if x]


experiment = pd.DataFrame(S, 
            columns=['language', 
                     'lesson', 'batch_size', 'max_epochs', 'training_time', 'optimizer', 'lr',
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
                         'training_time': 'real',
                         'optimizer': 'text',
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