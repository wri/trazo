"""Step 3 fine-tuning: LoRA adapters, UPGD, and model merging.

These are the properties that were silently wrong in the experiment code this
package is derived from, so they are asserted rather than assumed.
"""

import pytest

pytestmark = pytest.mark.heavy

torch = pytest.importorskip("torch", reason="needs the pt3 extra")


@pytest.fixture
def tiny_unet():
    smp = pytest.importorskip("segmentation_models_pytorch", reason="needs the pt3 extra")
    return smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=8, classes=3)


# ---------------------------------------------------------------- LoRA


def test_inject_lora_wraps_layers_and_freezes_base(tiny_unet):
    from trazo.pt3_finetune.lora import inject_lora, mark_only_lora_as_trainable

    total_before = sum(p.numel() for p in tiny_unet.parameters())
    inject_lora(tiny_unet, r=4, lora_alpha=1.0, lora_dropout=0.1)
    trainable = mark_only_lora_as_trainable(tiny_unet, bias="none")

    assert trainable > 0, "LoRA injection produced no trainable parameters"
    assert trainable < total_before * 0.5, "LoRA should train a small fraction of weights"
    for name, param in tiny_unet.named_parameters():
        if "lora_" not in name:
            assert not param.requires_grad, f"base weight {name} is still trainable"


def test_lora_starts_as_identity(tiny_unet):
    """lora_B initializes to zero, so the wrapped model must start unchanged."""
    from trazo.pt3_finetune.lora import inject_lora

    x = torch.randn(1, 8, 64, 64)
    tiny_unet.eval()
    with torch.no_grad():
        before = tiny_unet(x)

    inject_lora(tiny_unet, r=4, lora_alpha=1.0)
    tiny_unet.eval()
    with torch.no_grad():
        after = tiny_unet(x)

    assert torch.allclose(before, after, atol=1e-5), (
        "LoRA changed the model output before any training step"
    )


def test_lora_does_not_duplicate_base_parameters(tiny_unet):
    """The wrapper must not re-register the wrapped conv's parameters."""
    from trazo.pt3_finetune.lora import inject_lora

    inject_lora(tiny_unet, r=4)
    ids = [id(p) for p in tiny_unet.parameters()]
    assert len(ids) == len(set(ids)), "a parameter is registered more than once"


def test_lora_dropout_is_applied(tiny_unet):
    """Dropout was accepted and ignored in the original implementation."""
    from trazo.pt3_finetune.lora import ConvLoRA, inject_lora

    inject_lora(tiny_unet, r=4, lora_dropout=0.5)
    wrappers = [m for m in tiny_unet.modules() if isinstance(m, ConvLoRA)]
    assert wrappers
    assert any(isinstance(w.lora_dropout, torch.nn.Dropout) for w in wrappers)


def test_inject_lora_raises_when_nothing_wrapped():
    from trazo.pt3_finetune.lora import inject_lora

    empty = torch.nn.Module()
    with pytest.raises(RuntimeError, match="wrapped no layers"):
        inject_lora(empty, r=4)


# ---------------------------------------------------------------- UPGD


def test_upgd_step_changes_weights_and_stays_finite():
    from trazo.pt3_finetune.optimizers import UPGD

    layer = torch.nn.Linear(8, 4)
    before = layer.weight.detach().clone()
    opt = UPGD(layer.parameters(), lr=1e-2)

    loss = layer(torch.randn(16, 8)).pow(2).mean()
    loss.backward()
    opt.step()

    assert torch.isfinite(layer.weight).all(), "UPGD produced non-finite weights"
    assert not torch.equal(before, layer.weight.detach()), "UPGD did not update anything"


def test_upgd_survives_zero_gradients():
    """A zero global utility maximum used to divide by zero and yield NaNs."""
    from trazo.pt3_finetune.optimizers import UPGD

    layer = torch.nn.Linear(4, 4)
    opt = UPGD(layer.parameters(), lr=1e-3, sigma=0.0)
    layer.weight.grad = torch.zeros_like(layer.weight)
    layer.bias.grad = torch.zeros_like(layer.bias)

    opt.step()
    assert torch.isfinite(layer.weight).all()


def test_upgd_skips_frozen_parameters():
    from trazo.pt3_finetune.optimizers import UPGD

    layer = torch.nn.Linear(4, 4)
    layer.bias.requires_grad = False
    frozen = layer.bias.detach().clone()

    opt = UPGD([p for p in layer.parameters()], lr=1e-2)
    layer(torch.randn(8, 4)).sum().backward()
    opt.step()

    assert torch.equal(frozen, layer.bias.detach()), "UPGD updated a frozen parameter"


# ---------------------------------------------------------------- merging


@pytest.fixture
def base_and_finetuned(tmp_path):
    base = {"w": torch.zeros(4, 4), "b": torch.zeros(4), "num_batches_tracked": torch.tensor(3)}
    ft1 = {"w": torch.full((4, 4), 2.0), "b": torch.full((4,), 1.0),
           "num_batches_tracked": torch.tensor(9)}
    ft2 = {"w": torch.full((4, 4), -3.0), "b": torch.full((4,), 0.5),
           "num_batches_tracked": torch.tensor(9)}
    paths = []
    for name, state in (("base", base), ("ft1", ft1), ("ft2", ft2)):
        p = tmp_path / f"{name}.ckpt"
        torch.save({"state_dict": state}, p)
        paths.append(p)
    return paths


def test_task_vector_is_the_delta(base_and_finetuned):
    from trazo.pt3_finetune.merge import TaskVector

    base, ft1, _ = base_and_finetuned
    tv = TaskVector(base, ft1)
    assert torch.allclose(tv.vector["w"], torch.full((4, 4), 2.0))
    assert "num_batches_tracked" not in tv.vector, "integer buffers must be excluded"


def test_magmax_keeps_largest_magnitude(base_and_finetuned):
    from trazo.pt3_finetune.merge import TaskVector, magmax

    base, ft1, ft2 = base_and_finetuned
    merged = magmax([TaskVector(base, ft1), TaskVector(base, ft2)])

    # w: |-3| > |2| so the negative delta wins; b: 1.0 > 0.5 so the first wins.
    assert torch.allclose(merged.vector["w"], torch.full((4, 4), -3.0))
    assert torch.allclose(merged.vector["b"], torch.full((4,), 1.0))


def test_merge_checkpoints_applies_scaling(base_and_finetuned):
    from trazo.pt3_finetune.merge import merge_checkpoints

    base, ft1, ft2 = base_and_finetuned
    state = merge_checkpoints(base, [ft1, ft2], method="magmax", scaling_coef=0.5)
    assert torch.allclose(state["w"], torch.full((4, 4), -1.5))
    assert torch.equal(state["num_batches_tracked"], torch.tensor(3))


def test_task_vector_addition_and_negation(base_and_finetuned):
    from trazo.pt3_finetune.merge import TaskVector

    base, ft1, ft2 = base_and_finetuned
    a, b = TaskVector(base, ft1), TaskVector(base, ft2)
    assert torch.allclose((a + b).vector["w"], torch.full((4, 4), -1.0))
    assert torch.allclose((-a).vector["w"], torch.full((4, 4), -2.0))


def test_apply_to_rejects_unrelated_checkpoint(tmp_path, base_and_finetuned):
    from trazo.pt3_finetune.merge import TaskVector

    base, ft1, _ = base_and_finetuned
    other = tmp_path / "other.ckpt"
    torch.save({"state_dict": {"totally_different": torch.zeros(2)}}, other)

    with pytest.raises(ValueError, match="shares no keys"):
        TaskVector(base, ft1).apply_to(other)


# ---------------------------------------------------------------- CLI wiring


def test_finetune_cli_forwards_every_flag():
    from trazo.pt3_finetune.cli import build_finetune_args

    args = build_finetune_args(
        "cfg.yaml",
        strategy="lora",
        checkpoint="ftw.ckpt",
        data_dir="/data/region",
        output_dir="/models/ft",
        max_epochs=5,
        lr=1e-4,
        extra=["--data.init_args.batch_size=8"],
    )
    assert args[0] == "fit"
    assert "--model.init_args.strategy=lora" in args
    assert "--model.init_args.pretrained_ckpt=ftw.ckpt" in args
    assert "--data.init_args.root=/data/region" in args
    assert "--trainer.default_root_dir=/models/ft" in args
    assert "--trainer.max_epochs=5" in args
    assert "--model.init_args.lr=0.0001" in args
    assert "--data.init_args.batch_size=8" in args


def test_bundled_configs_exist_for_every_strategy():
    import yaml

    from trazo.pt3_finetune.cli import STRATEGY_CONFIGS, default_config_for

    for strategy in STRATEGY_CONFIGS:
        path = default_config_for(strategy)
        assert path.is_file(), f"missing bundled config for {strategy}: {path}"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["model"]["init_args"]["strategy"] == strategy
        assert cfg["model"]["class_path"].endswith("FineTuneTask")


def test_lora_preserves_output_shape_on_efficientnet():
    """The original wrapper broke stride-2 same-padding convs.

    EfficientNet keeps its padding in a separate module, so re-running the
    convolution with `padding=self.conv.padding` dropped a pixel and the U-Net
    skip connections failed. Guard the shape explicitly.
    """
    smp = pytest.importorskip("segmentation_models_pytorch", reason="needs the pt3 extra")
    pytest.importorskip("efficientnet_pytorch", reason="needs the efficientnet encoder")
    from trazo.pt3_finetune.lora import inject_lora

    model = smp.Unet(encoder_name="efficientnet-b3", encoder_weights=None,
                     in_channels=8, classes=3).eval()
    x = torch.randn(1, 8, 256, 256)
    with torch.no_grad():
        before = model(x)

    inject_lora(model, r=4, lora_alpha=1.0, lora_dropout=0.1)
    model.eval()
    with torch.no_grad():
        after = model(x)

    assert after.shape == before.shape
    assert torch.allclose(before, after, atol=1e-4)


def _effnet_unet():
    smp = pytest.importorskip("segmentation_models_pytorch", reason="needs the pt3 extra")
    pytest.importorskip("efficientnet_pytorch", reason="needs the efficientnet encoder")
    return smp.Unet(encoder_name="efficientnet-b3", encoder_weights=None,
                    in_channels=8, classes=3)


def test_lora_adapts_the_efficientnet_encoder():
    """efficientnet-pytorch convs are Conv2dStaticSamePadding with no `.conv`.

    The earlier lookup skipped every one of them, so a "LoRA" run on the
    default backbone only adapted the decoder and head (11 convs).
    """
    from trazo.pt3_finetune.lora import ConvLoRA, inject_lora

    model = _effnet_unet()
    inject_lora(model, r=4)
    in_encoder = sum(isinstance(m, ConvLoRA) for m in model.encoder.modules())
    assert in_encoder > 100


def test_fold_lora_reproduces_the_adapted_model():
    """A folded checkpoint must load into a plain model and give the same output."""
    from trazo.pt3_finetune.lora import fold_lora_state_dict, inject_lora

    torch.manual_seed(0)
    model = _effnet_unet()
    plain_keys = set(model.state_dict())
    inject_lora(model, r=4, lora_alpha=2.0)
    for name, p in model.named_parameters():
        if name.endswith("lora_B"):
            torch.nn.init.normal_(p, std=0.05)  # non-zero, so the fold matters
    model.eval()
    x = torch.randn(1, 8, 128, 128)
    with torch.no_grad():
        adapted = model(x)

    folded = fold_lora_state_dict(model.state_dict(), scaling=2.0 / 4)
    assert set(folded) == plain_keys

    plain = _effnet_unet()
    plain.load_state_dict(folded, strict=True)
    plain.eval()
    with torch.no_grad():
        assert torch.allclose(plain(x), adapted, atol=1e-4)


def test_merge_folds_lora_checkpoints(tmp_path):
    """Merging used to drop LoRA deltas silently: their keys match nothing."""
    from trazo.pt3_finetune.lora import inject_lora
    from trazo.pt3_finetune.merge import load_state_dict

    model = _effnet_unet()
    inject_lora(model, r=4, lora_alpha=1.0)
    path = tmp_path / "lora.ckpt"
    torch.save({"state_dict": model.state_dict(),
                "hyper_parameters": {"lora_rank": 4, "lora_alpha": 1.0}}, path)
    state = load_state_dict(path)
    assert not any("lora_" in k or ".conv.weight" in k for k in state)

    torch.save({"state_dict": model.state_dict()}, path)
    with pytest.raises(ValueError, match="lora_alpha"):
        load_state_dict(path)


# ------------------------------------------------- merging against theta_0


def test_single_checkpoint_magmax_without_reference_is_the_finetuned_model(
        base_and_finetuned, capsys):
    from trazo.pt3_finetune.merge import merge_checkpoints

    base, ft1, _ = base_and_finetuned
    state = merge_checkpoints(base, [ft1], method="magmax")
    assert torch.allclose(state["w"], torch.full((4, 4), 2.0))
    assert "reproduces that checkpoint exactly" in capsys.readouterr().out


def test_magmax_against_pretrained_reference_merges_one_checkpoint(tmp_path):
    """The paper's setup: base and fine-tuned both measured from theta_0."""
    from trazo.pt3_finetune.merge import merge_checkpoints

    theta0 = {"enc": torch.tensor([0.0, 0.0, 0.0, 0.0])}
    base = {"enc": torch.tensor([1.0, 1.0, -1.0, 0.2]),
            "dec": torch.tensor([5.0, 5.0]),
            "num_batches_tracked": torch.tensor(7)}
    # Element 0 moves farther from theta_0, 1 moves back toward it, 2 moves
    # farther on the negative side, 3 crosses theta_0 and ends farther away.
    tuned = {"enc": torch.tensor([1.5, 0.5, -1.4, -0.3]),
             "dec": torch.tensor([4.0, 6.0]),
             "num_batches_tracked": torch.tensor(9)}
    paths = {}
    for name, state in (("theta0", theta0), ("base", base), ("tuned", tuned)):
        paths[name] = tmp_path / f"{name}.ckpt"
        torch.save({"state_dict": state}, paths[name])

    state = merge_checkpoints(paths["base"], [paths["tuned"]], pretrained=paths["theta0"])

    assert torch.allclose(state["enc"], torch.tensor([1.5, 1.0, -1.4, -0.3]))
    # No theta_0 for the decoder: merged relative to base, the fine-tune wins.
    assert torch.allclose(state["dec"], torch.tensor([4.0, 6.0]))
    assert torch.equal(state["num_batches_tracked"], torch.tensor(7))

    half = merge_checkpoints(paths["base"], [paths["tuned"]], pretrained=paths["theta0"],
                             scaling_coef=0.5)
    assert torch.allclose(half["enc"], torch.tensor([0.75, 0.5, -0.7, -0.15]))
    assert torch.allclose(half["dec"], torch.tensor([4.5, 5.5]))


def test_pretrained_reference_accepts_a_bare_encoder_file(tmp_path):
    from trazo.pt3_finetune.merge import pretrained_reference

    base = tmp_path / "base.ckpt"
    torch.save({"state_dict": {"model.encoder.conv.weight": torch.zeros(2, 8),
                               "model.encoder.stem.weight": torch.zeros(2, 8),
                               "model.decoder.w": torch.zeros(3)}}, base)
    encoder = tmp_path / "encoder.pth"
    # The stem has 3 input channels in the encoder file and 8 in the model.
    torch.save({"conv.weight": torch.ones(2, 8), "stem.weight": torch.ones(2, 3)}, encoder)

    reference = pretrained_reference(encoder, base)
    assert set(reference) == {"model.encoder.conv.weight"}

    unrelated = tmp_path / "unrelated.pth"
    torch.save({"something.else": torch.ones(1)}, unrelated)
    with pytest.raises(ValueError, match="share no tensors"):
        pretrained_reference(unrelated, base)


def test_merge_rejects_a_different_architecture(tmp_path, base_and_finetuned):
    """Mismatched tensors used to be skipped, leaving a half-merged model."""
    from trazo.pt3_finetune.merge import merge_checkpoints

    base, _, _ = base_and_finetuned
    other = tmp_path / "other.ckpt"
    torch.save({"state_dict": {"w": torch.zeros(8, 8), "b": torch.zeros(4)}}, other)
    with pytest.raises(ValueError, match="same architecture"):
        merge_checkpoints(base, [other])


def test_sum_cannot_drive_batchnorm_variance_negative(tmp_path):
    from trazo.pt3_finetune.merge import merge_checkpoints

    paths = []
    for name, value in (("base", 1.0), ("a", 0.4), ("b", 0.4)):
        p = tmp_path / f"{name}.ckpt"
        torch.save({"state_dict": {"bn.running_var": torch.full((3,), value)}}, p)
        paths.append(p)
    state = merge_checkpoints(paths[0], paths[1:], method="sum")
    assert (state["bn.running_var"] > 0).all()


def test_merged_checkpoint_loads_like_a_trained_one(tmp_path):
    """The merged file must load with load_from_checkpoint, as inference does.

    Without the hyperparameters Lightning builds the default architecture and
    the load fails, and the fine-tuning arguments must not come along or the
    plain task rejects them.
    """
    pytest.importorskip("lightning", reason="needs the pt3 extra")
    pytest.importorskip("torchgeo", reason="needs the pt3 extra")
    pytest.importorskip("hickle", reason="needs the pt4 extra")
    from trazo.pt3_finetune.merge import write_merged_checkpoint
    from trazo.pt4_train.trainers import CustomSemanticSegmentationTask

    hparams = dict(model="unet", backbone="resnet18", in_channels=8, num_classes=3,
                   loss="ce", ignore_index=3)
    paths = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        task = CustomSemanticSegmentationTask(**hparams)
        path = tmp_path / f"{seed}.ckpt"
        torch.save({
            "state_dict": task.state_dict(),
            "hyper_parameters": {**dict(task.hparams), "strategy": "full",
                                 "pretrained_ckpt": "/gone/base.ckpt"},
            "pytorch-lightning_version": "2.0.0",
            "optimizer_states": [{"state": {0: torch.zeros(1000)}}],
        }, path)
        paths.append(path)

    out = write_merged_checkpoint(paths[0], [paths[1]], tmp_path / "merged.ckpt",
                                  scaling_coef=0.5)
    saved = torch.load(out, weights_only=False)
    assert "optimizer_states" not in saved
    assert saved["hyper_parameters"]["backbone"] == "resnet18"
    assert "pretrained_ckpt" not in saved["hyper_parameters"]
    assert saved["trazo_merge"]["scaling_coef"] == 0.5

    loaded = CustomSemanticSegmentationTask.load_from_checkpoint(out, map_location="cpu")
    expected = torch.load(paths[0], weights_only=False)["state_dict"]
    other = torch.load(paths[1], weights_only=False)["state_dict"]
    key = "model.segmentation_head.0.weight"
    assert torch.allclose(loaded.state_dict()[key], (expected[key] + other[key]) / 2, atol=1e-6)
