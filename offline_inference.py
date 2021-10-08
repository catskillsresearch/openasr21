import numpy as np
import pyaudio as pa
import wave
from FrameVAD import FrameVAD

def offline_inference(data_layer, data_loader, vad_model, demo, wave_file, STEP = 0.025, WINDOW_SIZE = 0.5, threshold=0.5):
    
    FRAME_LEN = STEP # infer every STEP seconds 
    CHANNELS = 1 # number of audio channels (expect mono signal)
    RATE = 16000 # sample rate, Hz
    CHUNK_SIZE = int(FRAME_LEN*RATE)

    vad = FrameVAD(data_layer, data_loader, vad_model, model_definition = {
                   'sample_rate': demo.SAMPLE_RATE,
                   'AudioToMFCCPreprocessor': demo.cfg.preprocessor,
                   'JasperEncoder': demo.cfg.encoder,
                   'labels': demo.cfg.labels
               },
               threshold=threshold,
               frame_len=FRAME_LEN, frame_overlap = (WINDOW_SIZE-FRAME_LEN)/2,
               offset=0)
    wf = wave.open(wave_file, 'rb')
    print("REMOVE USE OF PYAUDIO")
    p = pa.PyAudio()
    
    empty_counter = 0

    preds = []
    proba_b = []
    proba_s = []
    
    stream = p.open(format=p.get_format_from_width(wf.getsampwidth()),
                    channels=CHANNELS,
                    rate=RATE,
                    output = True)

    data = wf.readframes(CHUNK_SIZE)

    while len(data) > 0:

        data = wf.readframes(CHUNK_SIZE)
        signal = np.frombuffer(data, dtype=np.int16)
        result = vad.transcribe(signal)

        preds.append(result[0])
        proba_b.append(result[2])
        proba_s.append(result[3])
        
        if len(result):
            # print(result,end='\n')
            empty_counter = 3
        elif empty_counter > 0:
            empty_counter -= 1
            if empty_counter == 0:
                pass
                # print(' ',end='')
                
    p.terminate()
    vad.reset()
    
    return preds, proba_b, proba_s
