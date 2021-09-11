#!/home/catskills/anaconda3/envs/nemo/bin/python

import os, sys
import numpy as np
import pandas as pd
from db import db

os.environ['MKL_THREADING_LAYER'] = 'GNU'

conn = db()

language = sys.argv[1]

start_from = sys.argv[2]

for i in range(1000):
    query = f"select lesson, train_wer from experiment where min_duration=16 and lesson >= {start_from}"
    experiments = pd.read_sql(query, con = conn)
    best_epoch = int(experiments[experiments.train_wer == experiments.train_wer.min()].values[-1][0])
    next_epoch = experiments.lesson.max()+1
    cmd = f'lesson {language} {best_epoch} {next_epoch}'
    print(cmd)
    os.system(cmd)

os._exit(0)
