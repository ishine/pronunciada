import numpy as np
import pytest

from pronunciada.acoustic import LAYERS, USUAL_LAYERS, AcousticModel, check_precision, greedy_tokens, layers_for, sessions
from pronunciada.audio import fbank, num_fbank_frames
from pronunciada.text.ipa import load_tokens


def test_greedy_tokens_collapse():
    toks = load_tokens()
    ids = [0, 3, 10, 10, 0, 10, 11, 11, 3, 2, 12]
    lp = np.full((len(ids), 127), -10.0)
    lp[np.arange(len(ids)), ids] = 0.0
    out = greedy_tokens(lp)
    assert out == [(toks[10], 2, 4), (toks[10], 5, 6), (toks[11], 6, 8), (toks[12], 10, 11)]
    assert greedy_tokens(np.zeros((0, 127))) == []


def test_frame_count_formula():
    assert AcousticModel.num_output_frames(9) == 1
    assert AcousticModel.num_output_frames(456) == 224
    assert AcousticModel.num_output_frames(3) == 1      # padded to the 9-frame minimum


@pytest.mark.model
def test_posteriors_shape_timing_and_normalisation(acoustic_model, tts):
    wav = tts("Hello there, how are you?")
    lp = acoustic_model.posteriors(wav)
    T = num_fbank_frames(len(wav))
    assert lp.shape == ((T - 7) // 2, 127) and lp.dtype == np.float32
    np.testing.assert_allclose(np.logaddexp.reduce(lp, axis=1), 0.0, atol=1e-3)
    for n in (9, 10, 11, 57, 100, 101):
        out = acoustic_model.posteriors_from_features(fbank(wav)[:n])
        assert len(out) == (n - 7) // 2
    assert acoustic_model.frame_shift == pytest.approx(0.02)
    assert acoustic_model.frame_to_time(10) == pytest.approx(0.23)
    heard = "".join(t for t, _, _ in acoustic_model.greedy(lp))
    assert "h" in heard and "ɛ" in heard and "j" in heard


@pytest.mark.model
def test_onset_timing(acoustic_model, tts):
    wav = tts("Seven.")
    pad = np.zeros(16000, dtype=np.float32)
    lp = acoustic_model.posteriors(np.concatenate([pad, wav]))
    first = acoustic_model.greedy(lp)[0]
    onset = 1.0 + np.argmax(np.abs(wav) > 0.02) / 16000
    assert abs(acoustic_model.frame_to_time(first[1]) - onset) < 0.08


@pytest.mark.model
def test_short_audio(acoustic_model):
    for n in (0, 50, 1000):
        lp = acoustic_model.posteriors(np.zeros(n, dtype=np.float32))
        assert lp.shape == (1, 127) and np.isfinite(lp).all()


def test_layer_selections():
    assert layers_for(True) == USUAL_LAYERS and layers_for("all") == tuple(LAYERS)
    got = layers_for({"enc2", "enc0"})
    assert set(got) == {"enc0", "enc2", *USUAL_LAYERS} and list(got) == [k for k in LAYERS if k in got]
    with pytest.raises(KeyError):
        layers_for({"enc9"})


@pytest.mark.model
def test_inner_layers_leave_the_sounds_alone():
    x = np.random.default_rng(0).standard_normal((300, 80)).astype(np.float32) - 5
    plain = AcousticModel(threads=2)
    lp = plain.posteriors_from_features(x)
    assert plain.posteriors_from_features(x, return_embeddings=True)[1] is None
    for sel, names in ((True, USUAL_LAYERS), ("all", tuple(LAYERS)), (("enc0", "enc1", "enc5"), None)):
        got, emb = AcousticModel(threads=2, embeddings=sel).posteriors_from_features(x, return_embeddings=True)
        assert np.array_equal(got, lp)
        assert names is None or tuple(emb) == names
        assert all(v.shape == (len(lp), LAYERS[k][2] - LAYERS[k][1]) and v.dtype == np.float32 for k, v in emb.items())


@pytest.mark.model
def test_scorers_share_one_pair_of_models():
    a, b = AcousticModel(threads=2), AcousticModel(threads=2, embeddings="all")
    assert a.ciada is b.ciada and a.addon is b.addon and sessions(2)[0] is a.ciada


def test_there_is_one_model():
    import pronunciada

    check_precision(None)
    with pytest.warns(DeprecationWarning):
        check_precision("q4")
    for gone in ("fp32", "fp16", "int8"):
        with pytest.raises(ValueError, match="was removed"):
            check_precision(gone)
    with pytest.raises(ValueError, match="there is one model"):
        check_precision("int4")
    with pytest.raises(ValueError, match="was removed"):
        pronunciada.Scorer("en", precision="fp32")
    assert issubclass(pronunciada.ModelDownloadError, RuntimeError)       # the name older callers catch


def test_a_damaged_add_on_is_reported(tmp_path, monkeypatch):
    import pronunciada
    from pronunciada import acoustic as A

    (tmp_path / "addon.onnx").write_bytes(b"not a model")
    monkeypatch.setenv("PRONUNCIADA_ADDON", str(tmp_path / "addon.onnx"))
    A._load.cache_clear()
    try:
        with pytest.raises(pronunciada.ModelDownloadError):
            A.sessions(1)
    finally:
        A._load.cache_clear()


@pytest.mark.model
def test_the_second_opinion_travels_with_the_layers(tts):
    from pronunciada.acoustic import SECOND, SECOND_LAYERS

    wav = tts("Hello there.")
    lp, plain = AcousticModel(threads=1, embeddings=True).posteriors_from_features(fbank(wav), return_embeddings=True)
    lp2, both = AcousticModel(threads=1, embeddings=True, second=True).posteriors_from_features(fbank(wav), return_embeddings=True)
    assert set(both) - set(plain) == {SECOND + "lp", *SECOND_LAYERS}
    np.testing.assert_array_equal(lp, lp2)
    assert both[SECOND + "lp"].shape == lp.shape and not np.allclose(both[SECOND + "lp"], lp, atol=0.1)
    np.testing.assert_allclose(np.logaddexp.reduce(both[SECOND + "lp"], axis=1), 0.0, atol=1e-3)
