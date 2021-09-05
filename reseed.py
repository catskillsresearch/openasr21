import random
import datetime

def reseed():
    seed = int(datetime.datetime.now().timestamp())
    random.seed(seed)

