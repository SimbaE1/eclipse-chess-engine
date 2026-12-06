Eclipse chess engine
====================

This folder has the Eclipse engine program. It also needs its neural net,
which is a separate download because it is large (about 92 MB):

  1. Download @NET_FILE@ from the @NET_TAG@ release:
     https://github.com/SimbaE1/eclipse-chess-engine/releases/tag/@NET_TAG@
  2. Put it in this folder, next to the eclipse program.

That's all: Eclipse finds the net by itself when it sits next to the program
(as eclipse.nnue or @NET_FILE@). If you keep it somewhere else, set the
engine's EvalFile option to the file's full path in your chess GUI.

Then add the eclipse program as a UCI engine in your GUI (Arena, Cute Chess,
BanksiaGUI, En Croissant, ...).

Which download?
  *-avx2    for most computers from about 2015 on (faster)
  plain     for older x86-64 computers, if the avx2 one crashes at start
  arm64     Apple Silicon Macs (M1 and later)

macOS: the first time, right-click the program and choose Open (it is not
signed), or run:  xattr -d com.apple.quarantine eclipse

If the engine log says "no NNUE net loaded", the net was not found or is the
wrong kind: v1.3+ needs the narrow net (@NET_FILE@); the older wide
eclipse.nnue from v1.0-v1.2 gives "arch mismatch".

Options, Syzygy tablebases and more:
https://github.com/SimbaE1/eclipse-chess-engine#readme

License: GPL-3.0-or-later (see LICENSE).
