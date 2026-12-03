import sys
from types import SimpleNamespace

# The real model is a ~90 MB download. Tests install a fake model instead.
sys.modules.setdefault("sentence_transformers", SimpleNamespace(SentenceTransformer=object))
