from db import db
from random import shuffle
import pandas as pd
from jsave import jsaverows
from omegaconf import OmegaConf
from duplicate_to import duplicate_to
from reseed import reseed

def training_manifest(cfg, L):
    words = L.max_words
    seconds = L.max_duration
    if 'n_train' in L:
        _n_train = L.n_train
        _n_validation = L.n_validation
    else:
        _n_train = None

    reseed()
    conn = db()
    query = f"""
            select recording, start, finish, n_seconds, n_words, txt 
            from corpus 
            where language='{cfg.catskills.language}' 
              and n_words > 0
              and n_graphemes > 0
              and n_seconds > 0.5
              and txt != ''"""
    Manifest=pd.read_sql(query, conn)
    conn.close()

    cfg.catskills.tokenizer_manifest_fn = f'{cfg.exp_manager.exp_dir}/tokenizer_manifest.json'
    tokenizer_manifest_js = [{
        'audio_filepath':
        f'../NIST/{cfg.catskills.challenge}_{cfg.catskills.language}/build/wav_split/{sample.recording}_{sample.start}_{sample.finish}.wav', 
        'duration': sample.n_seconds, 
        'text': sample.txt}
        for _, sample in Manifest.iterrows()]
    jsaverows(cfg.catskills.tokenizer_manifest_fn, tokenizer_manifest_js)

    cfg.catskills.manifest_fn = f'{cfg.exp_manager.exp_dir}/manifest.json'
    manifest = Manifest[(Manifest.n_words <= words) & (Manifest.n_seconds <= seconds)]
    manifest_js = [{
        'audio_filepath':
        f'../NIST/{cfg.catskills.challenge}_{cfg.catskills.language}/build/wav_split/{sample.recording}_{sample.start}_{sample.finish}.wav', 
        'duration': sample.n_seconds, 
        'text': sample.txt}
        for _, sample in manifest.iterrows()]

    shuffle(manifest_js)
    jsaverows(cfg.catskills.manifest_fn, tokenizer_manifest_js)
    n_manifest = 2*int(len(manifest_js)/2.)
    manifest_js = manifest_js[0:n_manifest]
    train_pct = cfg.catskills.train_pct
    n_train = int(train_pct * n_manifest)
    n_train = 2*int(n_train/2.)
    train_manifest_js = manifest_js[0:n_train]
    validation_manifest_js = manifest_js[n_train:]

    if _n_train:
        n_train = _n_train
        n_validation = _n_validation
        n_manifest = n_train + n_validation
        train_manifest_js = duplicate_to(train_manifest_js, n_train)
        validation_manifest_js = duplicate_to(validation_manifest_js, n_validation)

    cfg.model.train_ds.manifest_filepath = f'{cfg.exp_manager.exp_dir}/train_manifest.json'
    cfg.model.validation_ds.manifest_filepath = f'{cfg.exp_manager.exp_dir}/validation_manifest.json'

    jsaverows(cfg.model.train_ds.manifest_filepath, train_manifest_js)
    jsaverows(cfg.model.validation_ds.manifest_filepath, validation_manifest_js)

    cfg.catskills.training_sample = OmegaConf.create({
        'max_words': words,
        'max_seconds': seconds,
        'n_manifest': n_manifest,
        'n_train': n_train,
        'n_validation': n_manifest - n_train})

    return cfg
