import numpy as np

def tonp(sound):
    sound1 = np.array(sound.get_array_of_samples())
    sound2 = sound1/sound1.max()
    return sound2