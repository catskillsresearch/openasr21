#!/usr/bin/bash
export challenge=openasr21
export language=farsi
export model=20079
export stage=../NIST
export samplerate=16000
#declare -a phases=("build" "dev")
#declare -a phases=("build")
declare -a phases=("dev")
for phase in "${phases[@]}" 
do
    export phase
    experiment.sh
done
