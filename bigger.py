#!/home/catskills/anaconda3/envs/nemo/bin/python

from omegaconf import OmegaConf, open_dict
import nemo, time, torch
import nemo.collections.asr as nemo_asr
from create_trainer import create_trainer
from omegaconf import open_dict
from praml import praml
from reload_model_with_trainer import reload_model_with_trainer
from bigger_model_with_trainer import bigger_model_with_trainer
from training_manifest import training_manifest
from praml import praml
from save_config import save_config
from evaluate_wer import evaluate_wer
import warnings
warnings.filterwarnings('ignore')
from glob import glob
import pandas as pd
from db import db
from wer_cost import wer_cost


def lesson(L, best_epoch, next_epoch):
    torch.autograd.set_detect_anomaly(True) 
    language = L.manifest.language
    fn = glob(f'../experiments/{language}/*/{language}-EncDecCTCModelBPE-spe-bpe-1024-lesson_{best_epoch}.yaml')[0]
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
        
    try:
        del cfg.model.spec_augment
    except:
        pass

    cfg = training_manifest(cfg, L.manifest, next_epoch)

    model, trainer = bigger_model_with_trainer(cfg, L)

    cfg.catskills.training_start_time = time.time()
    trainer.fit(model)
    cfg.catskills.training_end_time = time.time()
    
    root = f"{cfg.exp_manager.exp_dir}/{cfg.exp_manager.name}-lesson_{L.lesson}"
    cfg.catskills.config_fn = f"{root}.yaml"
    cfg.catskills.model_fn = f"{root}.nemo"
    model.save_to(cfg.catskills.model_fn)
    print("saved", cfg.catskills.model_fn)

    cfg.model.train_ds.batch_size = int(L.batch_size/1.5)
    cfg.model.validation_ds.batch_size = int(L.batch_size/1.5)

    print("CFG")
    praml(cfg.model.train_ds)

    with open_dict(L):
        L.validation_wer = float(evaluate_wer(model, cfg.model.validation_ds))
        L.train_wer = float(evaluate_wer(model, cfg.model.train_ds))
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

if __name__=="__main__":
    import sys
    lesson_plan = sys.argv[1]
    best_epoch = int(sys.argv[2])
    next_epoch = int(sys.argv[3])
    L = OmegaConf.load(lesson_plan)
    lesson(L, best_epoch, next_epoch)
