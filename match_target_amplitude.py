import pydub
from tonp import tonp
from copy import deepcopy
import soundfile as sf
import numpy as np

def match_target_amplitude(src, tgt, target_dBFS = -20.0, silence = 0.001, debug=False):
    sound = pydub.AudioSegment.from_wav(src)
    change_in_dBFS = target_dBFS - sound.dBFS
    sound1 = sound.apply_gain(change_in_dBFS)
    sound2 = pydub.effects.normalize(sound1)
    sound3 = deepcopy(tonp(sound2))
    sound3[np.abs(sound3) < silence] = 0
    sf.write(tgt, sound3, 16000)
    if debug:
        return tonp(sound), tonp(sound1), tonp(sound2), sound3