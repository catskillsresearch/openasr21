#!/home/catskills/anaconda3/envs/nemo/bin/python

import os

for i in range(5,1000):
    cmd = f'lessons {i} '
    print(cmd)
    os.system(cmd)
