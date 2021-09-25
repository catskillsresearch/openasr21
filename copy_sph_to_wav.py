import os
import librosa
import soundfile as sf

def copy_sph_to_wav(src):
    dst=src.replace('/audio/', '/wav/').replace('.sph', '.wav')
    if os.path.exists(dst):
        return False
    else:
        cmd='../sph2pipe_v2.5/sph2pipe'
        sr=16000
        os.system(f"{cmd} -f wav {src} {dst}")
        audio,sr1=librosa.load(dst, sr=sr)
        sf.write(dst, audio, sr)
        return True
