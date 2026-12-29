# voice + ducked quiet music, final -14 LUFS
ffmpeg -v error -y -i work/voice.wav -i work/music.wav -filter_complex \
"[0:a]aformat=channel_layouts=stereo,asplit=2[v][sc];[1:a]volume=-4dB[m];[m][sc]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=350[md];[v][md]amix=inputs=2:normalize=0:duration=longest,loudnorm=I=-14:TP=-1.5:LRA=9[o]" \
-map "[o]" -ar 48000 work/mix.wav
