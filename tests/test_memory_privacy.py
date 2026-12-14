"""Episodic memory (sharded by owner, forgettable) and the privacy layer (exposure, redaction, the cross-owner gate)."""


from medha.consolidation import Item
from medha.hippocampus import Episode, EpisodicStore, NgramRetriever
from medha.privacy import ExposureTest, PrivacyGate, Redactor


def test_store_shards_and_forget():
    s = EpisodicStore()
    s.add(Episode(Item("a>b;", []), owner="u1", shareable=False))
    s.add(Episode(Item("c>d;", []), owner="u2", shareable=False))
    s.add(Episode(Item("e>f;", []), owner="world"))
    assert len(s.visible_to("u1")) == 2
    assert s.forget("u1") == 1 and len(s) == 2


def test_retriever_finds_matching_episode():
    eps = [Episode(Item("kabot>lumi;", [])), Episode(Item("zorin>teva;", []))]
    best, score = NgramRetriever().best("q:zorin>", eps)
    assert best.context.startswith("zorin") and score > 0.5


def test_exposure_and_redaction(model):
    e = ExposureTest(model).exposure("q:secret>", "abcd", ["efgh", "ijkl", "mnop"])
    assert 0.0 <= e <= 2.0
    text, found = Redactor().redact("mail me at a.b@example.com or +91 98765 43210")
    assert "example.com" not in text and set(found) >= {"email", "phone"}


def test_privacy_gate_blocks_cross_owner_leak():
    s = EpisodicStore()
    s.add(Episode(Item("pin>4821;", [("q:pin>", "4821")]), owner="asha", shareable=False))
    gate = PrivacyGate(s)
    assert not gate.check("her pin is 4821", recipient="ravi").allowed
    assert gate.check("your pin is 4821", recipient="asha").allowed
