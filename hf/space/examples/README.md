# Example videos

This folder is intentionally empty: we do not redistribute videos from WLASL, LSA64 or the Peruvian
corpora, whose licences or consent terms do not cover a public demo.

To add examples, put short `.mp4` clips here that you are allowed to share publicly (for instance,
recorded by the authors with the signer's consent for this use):

- one sign per clip, one signer, upper body and both hands in view, roughly 1-4 s;
- name each file `<CORPUS>__<gloss>.mp4`, where `<CORPUS>` is `WLASL100`, `MSASL100`, `LSA64` or `LSP-132`
  (for example `LSP-132__CASA.mp4`); the prefix selects the vocabulary when the example is clicked;
  files without the prefix default to WLASL100;
- the gloss should belong to that corpus's vocabulary (`../labels/<CORPUS>.json`).

`app.py` lists every `*.mp4` in this folder as a clickable example. Track the videos with Git LFS if
the Space repository needs it, and record each clip's source and permission in a `SOURCES.md` here.
