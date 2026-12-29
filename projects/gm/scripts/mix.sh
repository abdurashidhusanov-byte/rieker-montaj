ffmpeg -v error -y -i work/voice.wav -i work/music.wav -filter_complex \
"[0:a]aformat=channel_layouts=stereo,asplit=2[v][sc];[1:a]volume=-2dB[m];[m][sc]sidechaincompress=threshold=0.02:ratio=8:attack=30:release=500[md];[v][md]amix=inputs=2:normalize=0:duration=longest,loudnorm=I=-14:TP=-1.5:LRA=10[o]" \
-map "[o]" -ar 48000 work/mix.wav
