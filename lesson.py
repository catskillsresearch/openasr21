#!/home/catskills/anaconda3/envs/nemo/bin/python

from omegaconf import OmegaConf, open_dict
from reload_model_with_trainer import reload_model_with_trainer
from training_manifest import training_manifest
from praml import praml
from save_config import save_config
from evaluate_wer import evaluate_wer
import warnings
warnings.filterwarnings('ignore')
from glob import glob
import torch
import pandas as pd
from db import db
from wer_cost import wer_cost
import time, os
from clr import clr

def lesson(L, best_epoch, next_epoch):
#    torch.autograd.set_detect_anomaly(True) 
    language = L.manifest.language
    fn = glob(f'nemo_experiments/*{best_epoch}.yaml')[0]
    print('loading', fn)
    L.from_lesson = best_epoch
    L.lesson = next_epoch
    cfg = OmegaConf.load(fn)

    with open_dict(cfg):
        cfg.model.train_ds.batch_size = L.batch_size
        cfg.model.train_ds.batch_size = L.batch_size
        cfg.model.validation_ds.batch_size = L.batch_size
        cfg.model.train_ds.max_duration = L.manifest.max_duration
        cfg.model.optim = L.optim

    cfg = training_manifest(cfg, L.manifest, next_epoch)
    
    model, trainer = reload_model_with_trainer(cfg, L)
    cfg.catskills.training_start_time = time.time()
    clr()
    trainer.fit(model)
    clr()
    cfg.catskills.training_end_time = time.time()
    
    root = f"{cfg.exp_manager.exp_dir}/{cfg.exp_manager.name}-lesson_{L.lesson}"
    cfg.catskills.config_fn = f"{root}.yaml"
    cfg.catskills.model_fn = f"{root}.nemo"
    model.save_to(cfg.catskills.model_fn)
    print("saved", cfg.catskills.model_fn)

    cfg.model.train_ds.batch_size = int(L.batch_size/1.5)
    cfg.model.validation_ds.batch_size = int(L.batch_size/1.5)

    with open_dict(L):
        L.validation_wer = 1 # float(evaluate_wer(model, cfg.model.validation_ds))
        L.train_wer = 1 # float(evaluate_wer(model, cfg.model.train_ds))
        L.wer_cost = wer_cost(L)

    with open_dict(cfg.catskills):
        cfg.catskills.lesson = L

    cfg.model.train_ds.batch_size = L.batch_size
    cfg.model.validation_ds.batch_size = L.batch_size

    save_config(cfg)
    
    praml(L)

    conn = db()
    S = [(language,
          L.lesson,
          L.batch_size,
          L.max_epochs,
          L.optim.lr,
          L.validation_wer,
          L.train_wer,
          L.manifest.min_duration,
          L.manifest.max_duration,
          L.manifest.min_words,
          L.manifest.max_words,
          L.manifest.min_graphemes,
          L.manifest.max_graphemes,
          cfg.catskills.training_sample.n_manifest,
          cfg.catskills.training_sample.n_train,
          cfg.catskills.training_sample.n_validation)]

    experiment = pd.DataFrame(S, 
            columns=['language', 
                     'lesson', 'batch_size', 'max_epochs', 'lr',
                     'validation_wer', 'train_wer',
                     'min_duration', 'max_duration', 'min_words', 'max_words','min_graphemes', 'max_graphemes',
                     'n_manifest', 'n_train', 'n_validation'])

    experiment.to_sql(name='experiment', con=conn,
                      if_exists='append', 
                      index = False, 
                      dtype={'language': 'text',
                             'lesson': 'integer',
                             'batch_size': 'integer',
                             'max_epochs': 'integer',
                             'validation_wer': 'real',
                             'train_wer': 'real',
                             'lr': 'real',
                             'min_duration': 'real', 
                             'max_duration': 'real',
                             'min_words': 'integer', 
                             'max_words': 'integer',
                             'min_graphemes': 'integer', 
                             'max_graphemes': 'integer',
                             'n_manifest': 'integer',
                             'n_train': 'integer',
                             'n_validation': 'integer'})

    if 0:
        AUDIO_FILENAME = '../NIST/openasr21_somali/build/wav/BABEL_OP3_405_80897_20150411_030723_outLine.wav'
        stm_dir = f'stm/{language}/build/{next_epoch}'
        shipping_dir = f'ship/{language}/build/{next_epoch}'
        phase = 'build'
        experiment = '3100_subwords'
        os.makedirs(stm_dir, exist_ok=True)
        os.makedirs(shipping_dir, exist_ok=True)
        mfn = cfg.catskills.model_fn
        asr_with_timecode(model, AUDIO_FILENAME, stm_dir, shipping_dir, phase, experiment, mfn, language)

if __name__=="__main__":
    import sys
    from asr_with_timecode import asr_with_timecode
    lesson_plan = sys.argv[1]
    best_epoch = int(sys.argv[2])
    next_epoch = int(sys.argv[3])
    L = OmegaConf.load(lesson_plan)
    lesson(L, best_epoch, next_epoch)

