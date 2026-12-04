# ZOLO — Phonk Edit (vertical 1080x1920, 30 fps, ~30 s)

Beat-synced vertical edit made fully from scratch:

- `zolo_phonk_edit.mp4` — final video (H.264 + AAC)
- `frames/` — 8 original AI-generated art frames (the "dataset")
- `edit/music.py` — synthesizes an original drift-phonk track (cowbell, 808 slides, clap, hats, risers) at 140 BPM → `track.wav` + `beats.json`
- `edit/render.py` — renders the edit: cuts on beats, punch zooms on kicks, RGB split, glitch slices, whip blur, flashes, kinetic text

Rebuild:
```bash
pip install numpy scipy pillow imageio-ffmpeg
cd edit && python3 music.py && python3 render.py 0 900 out.mp4
# then mux with track.wav using ffmpeg
```
The soundtrack is original (synthesized), so there are no copyright claims.
