import pytest

torch = pytest.importorskip("torch")

from pocketsign.models import GRAPH_MODELS, MODEL_NAMES, build_model, count_parameters  # noqa: E402

# Parameter counts at 100 classes with the paper's hyper-parameters (Tables 2 and 5).
EXPECTED = {
    "signert": 615_076,
    "pocketsign": 615_076,
    "cls_only_pos": 540_964,  # "Encoder only" of Table 5: PocketSign without the gate
    "spoter": 1_064_548,
    "silt": 1_064_740,
    "gcn_bert": 1_875_934,
    "pose_tgcn": 3_600_556,
}


@pytest.mark.parametrize("name,count", sorted(EXPECTED.items()))
def test_parameter_counts(name, count):
    assert count_parameters(build_model(name, 100)) == count


def test_gate_parameters():
    m = build_model("signert", 100)
    assert count_parameters(m.importance_predictor) == 74_112  # 2 x (192 x 192 + 192)
    assert count_parameters(m) - count_parameters(build_model("cls_only_pos", 100)) == 74_112


def test_head_scales_with_classes():
    assert count_parameters(build_model("signert", 132)) == 615_076 + 32 * 193


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forward_shapes(name):
    torch.manual_seed(0)
    m = build_model(name, 64).eval()
    T = 50 if name in GRAPH_MODELS else 37
    x = torch.randn(3, T, 192)
    with torch.no_grad():
        y = m(x) if name in GRAPH_MODELS else m(x, None)
    assert y.shape == (3, 64)


def test_gate_shape_and_range():
    m = build_model("signert", 10).eval()
    g = m.gate(torch.randn(2, 20, 192))
    assert g.shape == (2, 1, 192) and (g >= 0).all() and (g <= 1).all()


def test_padding_does_not_change_the_prediction():
    torch.manual_seed(0)
    m = build_model("signert", 10).eval()
    x = torch.randn(1, 25, 192)
    padded = torch.cat([x, torch.zeros(1, 15, 192)], 1)
    mask = torch.zeros(1, 40, dtype=torch.bool)
    mask[:, 25:] = True
    with torch.no_grad():
        torch.testing.assert_close(m(x, None), m(padded, mask), atol=1e-5, rtol=1e-5)


def test_static_gate_control():
    m = build_model("signert", 100, gate_mode="static")
    assert not hasattr(m, "importance_predictor")
    assert count_parameters(m) == 540_964 + 192


def test_unknown_model_is_an_error():
    with pytest.raises(ValueError):
        build_model("transformer_xl", 10)


def test_state_dict_names_match_the_original_code():
    keys = build_model("signert", 100).state_dict().keys()
    assert "importance_predictor.0.weight" in keys and "linear_class.weight" in keys and "cls_token" in keys
