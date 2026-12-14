# Example videos

Clickable examples of the demo: three WLASL100 test clips (DEAF, HELP, WHO) and three LSA64 clips from a
test signer (Thanks, Water, Birthday). The demo recognises each one correctly with the default
(lightweight) pose mode. Their sources and licences are in `SOURCES.md`.

To add examples, put short `.mp4` clips here that you are allowed to share publicly:

- one sign per clip, one signer, upper body and both hands in view, roughly 1-4 s;
- name each file `<MODEL>__<gloss>.mp4`, where `<MODEL>` is `WLASL100`, `MSASL100`, `LSA64`, `LSP-132`,
  `ASLCitizen100-ext`, `WLASL100-ext` or `MSASL100-ext`
  (for example `LSA64__Thanks.mp4`); the prefix selects the model when the example is clicked;
  files without the prefix default to WLASL100;
- the gloss should belong to that model's vocabulary.

`app.py` lists every `*.mp4` in this folder as a clickable example, labelled with the gloss from the
file name and the model, e.g. `DEAF (WLASL100)`. Record each clip's source and
permission in `SOURCES.md`.
