"""Dùng nhiều tên đồ trong cùng một lượt dò YOLOE."""

from types import SimpleNamespace

from live.find_detector import Detector


def test_detector_batches_synonym_embeddings():
    calls = []
    model = SimpleNamespace(
        get_text_pe=lambda labels, **kwargs: calls.append(labels) or "embedding",
        set_classes=lambda labels, embedding: calls.append((labels, embedding)),
    )
    detector = Detector.__new__(Detector)
    detector.target, detector.world, detector.model = None, False, model
    detector.set_target("cup, drinking glass")
    detector.set_target("cup, drinking glass")
    assert calls == [["cup", "drinking glass"], (["cup", "drinking glass"], "embedding")]
    assert detector.num_classes == 2
