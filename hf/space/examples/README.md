# Example videos

This folder is empty: videos from WLASL, MS-ASL, LSA64 and the Peruvian corpora are not redistributed.

To add examples, put short `.mp4` clips here that you are allowed to share publicly:

- one sign per clip, one signer, upper body and both hands in view, roughly 1-4 s;
- name each file `<MODEL>__<gloss>.mp4`, where `<MODEL>` is `WLASL100`, `MSASL100`, `LSA64`, `LSP-132`,
  `ASLCitizen100-ext`, `WLASL100-ext` or `MSASL100-ext`
  (for example `LSP-132__CASA.mp4`); the prefix selects the model when the example is clicked;
  files without the prefix default to WLASL100;
- the gloss should belong to that model's vocabulary.

`app.py` lists every `*.mp4` in this folder as a clickable example. Track the videos with Git LFS if
the Space repository needs it, and record each clip's source and permission in a `SOURCES.md` here.
