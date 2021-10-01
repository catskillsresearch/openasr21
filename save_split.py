from save_split_to_file import save_split_to_file
from save_split_to_sqlite import save_split_to_sqlite

def save_split(signal, sample_rate, artifact, text, start, end):
    audio = signal[start:end]
    save_split_to_file(audio, sample_rate, artifact, text, start, end)
    #save_split_to_sqlite(audio, sample_rate, artifact, text, start, end)
