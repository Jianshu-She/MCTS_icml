# mcts-common

Code shared by every method under [`methods/`](../methods/): grading, dataset loading and evaluation helpers.
Each method's `pyproject.toml` depends on it as a local path, so all methods score answers with the same code.

Keep its dependencies light: it is installed into every method's environment and on a Mac.
