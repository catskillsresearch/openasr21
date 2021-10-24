#!/usr/bin/bash
export challenge=openasr21
export language=farsi
export model=10302
export stage=../NIST
export samplerate=16000
declare -a phases=("build" "dev")

for phase in "${phases[@]}" 
do
    export phase
    experiment.sh
done
