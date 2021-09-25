#!/home/catskills/anaconda3/envs/nemo/bin/python

from omegaconf import OmegaConf, open_dict
from praml import praml
from copy import deepcopy
from training_manifest import training_manifest
from performance import performance
from wer_cost import wer_cost
import os, sys
os.environ['MKL_THREADING_LAYER'] = 'GNU'
language='farsi'
best_epoch = int(sys.argv[1])
prior_epoch = best_epoch-1
prior_fn=f'../experiments/farsi/2021-09-04_010/farsi-EncDecCTCModelBPE-spe-bpe-1024-lesson_{prior_epoch}.yaml'
X=OmegaConf.load(prior_fn)
best_fn=f'../experiments/farsi/2021-09-04_010/farsi-EncDecCTCModelBPE-spe-bpe-1024-lesson_{best_epoch}.yaml'
Y=OmegaConf.load(best_fn)
prior=performance(X)
current=performance(Y)
lesson=deepcopy(Y.catskills.lesson)
lesson.num_workers=1
lesson.max_epochs = 1

try:
    lesson.optim.sched.min_lr = 1e-30
except:
    pass

def train_it(lesson, id):
    fn=f'../experiments/{language}/2021-09-04_010/{language}-EncDecCTCModelBPE-spe-bpe-1024-pre_{id}.yaml'
    with open(fn, 'w', encoding='utf-8') as f:
        OmegaConf.save(config=lesson, f=f)
        print('TRAIN_IT saved', fn, 'lr', lesson.optim.lr)
    cmd = f'lesson.py {fn} {id-1} {id}'
    if id == 4619:
        print("AAGH")
        1/0
        quit()
    print("CMD", cmd)
    os.system(cmd)

def train_down(lesson, current):
    result_fn = f'../experiments/farsi/2021-09-04_010/farsi-EncDecCTCModelBPE-spe-bpe-1024-lesson_{lesson.lesson+1}.yaml'
    Z = OmegaConf.load(result_fn)
    lesson=deepcopy(Z.catskills.lesson)
    passes = 0
    max_passes = 1
    while Z.catskills.lesson.train_wer > current.train_wer and passes < max_passes:
        print(f'# new train WER {Z.catskills.lesson.train_wer} current {current.train_wer}')
        print(f'# Learning rate too high, retry this epoch with 80% of current learning rate {lesson.optim.lr} and smaller # of epochs')
        lesson.optim.lr = 0.8 * lesson.optim.lr
        lesson.max_epochs = 1
        print(f'# set lr = {lesson.optim.lr}')
        train_it(lesson, lesson.lesson)
        Z = OmegaConf.load(result_fn)

if current.train_wer < prior.train_wer and current.wer_cost <= 1.3*current.train_wer:  
    print('# Progress was made, so increase difficulty and reshuffle manifest')
    lesson.manifest.max_duration += .01
    lesson.manifest.shuffle = True
    train_it(lesson, lesson.lesson+1)
    quit()

elif current.n_manifest == prior.n_manifest and current.train_wer >= prior.train_wer:
    print('# Progress not increasing, so hold manifest, decrease learning rate and keep max_epochs short')
    lesson.manifest.shuffle = False
    lesson.optim.lr = 0.5 * lesson.optim.lr
    train_it(lesson, lesson.lesson+1)
    train_down(lesson, current)
    quit()

elif current.n_manifest > prior.n_manifest:
    print('# Previous manifest size changed, so get another pass at this LR before changing anything, and no shuffle')
    lesson.manifest.shuffle = False
    train_it(lesson, lesson.lesson+1)
    quit()

else:
    print('# Do some more work at this learning rate to try decrease the wer_cost')
    lesson.manifest.shuffle = False
    train_it(lesson, lesson.lesson+1)
    train_down(lesson, current)
    quit()

    
