import librosa

def get_signal(artifact):
    AUDIO_FILENAME = artifact['audio_filepath'] 
    signal, sample_rate = librosa.load(AUDIO_FILENAME, sr=None)
    return signal, sample_rate, AUDIO_FILENAME