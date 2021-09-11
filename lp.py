#!/home/catskills/anaconda3/envs/nemo/bin/python

import os, sys
lesson = sys.argv[1]
start = int(sys.argv[2])

for i in range(start, 10*start):
    cmd = f'lesson.py {lesson} {i} {i+1}'
    print(cmd)
    os.system(cmd)
