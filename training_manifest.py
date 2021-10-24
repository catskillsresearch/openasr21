#!/home/catskills/anaconda3/envs/nemo/bin/python

from db import db
from random import shuffle
import pandas as pd
from jsave import jsaverows
from omegaconf import OmegaConf
from reseed import reseed
from training_query import training_query

def training_manifest(cfg, L, lesson, add_tokenizer = False):

    reseed(lesson)
    conn = db()
    query = training_query(L)
    manifest=pd.read_sql(query, conn)
    conn.close()

    if add_tokenizer:
        cfg.catskills.tokenizer_manifest_fn = f'{cfg.exp_manager.exp_dir}/tokenizer_manifest.json'
        tokenizer_manifest_js = [{
            'audio_filepath':
            f'../NIST/{cfg.catskills.challenge}_{cfg.catskills.language}/build/wav_split/{sample.recording}_{sample.start}_{sample.finish}.wav', 
            'duration': sample.n_seconds, 
            'text': sample.txt}
            for _, sample in manifest.iterrows()]
        jsaverows(cfg.catskills.tokenizer_manifest_fn, tokenizer_manifest_js)

    cfg.catskills.manifest_fn = f'{cfg.exp_manager.exp_dir}/manifest.json'
    manifest_js = [{
        'audio_filepath':
        f'../NIST/{cfg.catskills.challenge}_{cfg.catskills.language}/build/wav_split/{sample.recording}_{sample.start}_{sample.finish}.wav', 
        'duration': sample.n_seconds, 
        'text': sample.txt}
        for _, sample in manifest.iterrows()] + \
      [{'audio_filepath':
        f'../NIST/{cfg.catskills.challenge}_{cfg.catskills.language}/build/wav_split_nrm/{sample.recording}_{sample.start}_{sample.finish}.wav', 
        'duration': sample.n_seconds, 
        'text': sample.txt}
        for _, sample in manifest.iterrows()]

    if L.shuffle:
        shuffle(manifest_js)
        print("SHUFFLE")
    else:
        print("NO SHUFFLE")

    jsaverows(cfg.catskills.manifest_fn, manifest_js)
    n_manifest = 2*int(len(manifest_js)/2.)
    manifest_js = manifest_js[0:n_manifest]
    train_pct = L.train_pct
    n_train = int(train_pct * n_manifest)
    n_train = 2*int(n_train/2.)
    train_manifest_js = manifest_js[0:n_train]
    validation_manifest_js = manifest_js[n_train:]

    cfg.model.train_ds.manifest_filepath = f'{cfg.exp_manager.exp_dir}/train_manifest.json'
    cfg.model.validation_ds.manifest_filepath = f'{cfg.exp_manager.exp_dir}/validation_manifest.json'

    jsaverows(cfg.model.train_ds.manifest_filepath, train_manifest_js)
    jsaverows(cfg.model.validation_ds.manifest_filepath, validation_manifest_js)

    L.n_manifest = n_manifest
    L.n_train = n_train
    L.n_validation = n_manifest - n_train

    cfg.catskills.training_sample = L

    return cfg

if __name__=="__main__":
    import sys
    from praml import praml
    L = OmegaConf.load(f'{sys.argv[1]}.yaml')
    cfg = OmegaConf.load(sys.argv[2])
    cfg = training_manifest(cfg, L.manifest)
    praml(L)
    praml(cfg.catskills.training_sample)
