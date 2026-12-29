"""One port in front of several single-model workers.

``hipengine serve`` runs the router. Each model runs in its own
``python -m hipengine.server`` process on one GPU, so unloading a model is
ending its process and a fault in one model cannot reach another. The router
itself never opens a GPU.
"""
