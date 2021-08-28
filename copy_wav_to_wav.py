import os
import librosa
import soundfile as sf

def copy_wav_to_wav(src):
    dst=src.replace('/audio/', '/wav/')
    if os.path.exists(dst):
        return False
    else:
        sr1=48000
        sr2=16000
        audio,sr1=librosa.load(src,sr=sr1)
        y_16k = librosa.resample(audio, sr1, sr2)
        sf.write(dst, y_16k, sr2)
        return True