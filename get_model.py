#!/home/catskills/anaconda3/envs/nemo/bin/python
# coding: utf-8

import json
from glob import glob
from omegaconf import OmegaConf
import nemo.collections.asr as nemo_asr

def get_model(best_epoch = 5018, language = 'farsi'):
    fn = glob(f'../experiments/{language}/*/{language}-EncDecCTCModelBPE-spe-bpe-1024-lesson_{best_epoch}.yaml')[0]
    cfg = OmegaConf.load(fn)
    asr_model = nemo_asr.models.EncDecCTCModelBPE.restore_from(cfg.catskills.model_fn);
    manifest_fn = asr_model.cfg.train_ds.manifest_filepath.replace('train_','')
    with open(manifest_fn, 'r', encoding='utf-8') as in_reader:
        corpus = [json.loads(line) for line in in_reader]
    return asr_model, corpus
