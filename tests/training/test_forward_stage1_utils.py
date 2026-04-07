from types import SimpleNamespace

from training.forward_stage1 import format_stage1_prompts, stage1_transformer_for_forward


def test_format_stage1_prompts_mentions_target_camera():
    prompts = format_stage1_prompts(["cross_left", "cross_right"])

    assert len(prompts) == 2
    assert "cross_left" in prompts[0]
    assert "cross_right" in prompts[1]


def test_stage1_transformer_for_forward_prefers_train_wrapper_when_present():
    base_transformer = object()
    wrapped_transformer = object()
    components = SimpleNamespace(transformer=base_transformer, train_transformer=wrapped_transformer)

    assert stage1_transformer_for_forward(components) is wrapped_transformer


def test_stage1_transformer_for_forward_falls_back_to_base_transformer():
    base_transformer = object()
    components = SimpleNamespace(transformer=base_transformer, train_transformer=None)

    assert stage1_transformer_for_forward(components) is base_transformer
