import soundfile as sf

def save_split_to_file(audio, sample_rate, artifact, text, start, end):
    afn = artifact['audio_filepath'][0:-4] + f"_split_{start}_{end}.wav"
    sf.write(afn, audio, sample_rate)
    tfn = afn.replace('/wav_split/', '/txt_split/').replace('.wav', '.txt')
    with open(tfn, 'w', encoding='utf-8') as f:
        f.write(text)
