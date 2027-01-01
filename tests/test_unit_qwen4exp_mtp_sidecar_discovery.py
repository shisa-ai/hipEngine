"""Unit: the Flash-Next MTP head is found beside its target and validated.

The target GGUF carries no NextN block, so ``hipengine serve --model <target>``
must locate the separately shipped head itself. Discovery searches by location,
nearest first, and admits a candidate only when its header passes the MTP GGUF
contract; these tests replace that header check so the search order is the
subject.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hipengine import llm
from hipengine.loading import gguf
from hipengine.loading import qwen4_exp_gguf
from hipengine.loading import qwen4_exp_mtp_gguf as mtp_gguf
from hipengine.loading.qwen4_dflash2 import qwen4_dflash2_contract
from hipengine.models.qwen4_exp import QWEN4_EXP_GGUF


@pytest.fixture
def contract(monkeypatch):
    """Treat files named ``mtp-ok*`` as passing the MTP head contract."""

    monkeypatch.setattr(gguf, "load_gguf_index", lambda path: SimpleNamespace(path=Path(path)))
    monkeypatch.setattr(
        mtp_gguf,
        "validate_qwen4_exp_mtp_gguf",
        lambda infos, *, layout: SimpleNamespace(
            passed=layout == mtp_gguf.FLASH_NEXT_MTP_LAYOUT and infos[0].path.name.startswith("mtp-ok")
        ),
    )


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def _target(root: Path) -> Path:
    shard_dir = root / "unsloth-Flash-Next-UD-Q4_K_XL" / "UD-Q4_K_XL"
    for index in range(1, 3):
        _touch(shard_dir / f"Flash-Next-UD-Q4_K_XL-0000{index}-of-00002.gguf")
    return shard_dir


def test_sibling_mtp_directory_of_the_artifact_repo_is_found(tmp_path, contract) -> None:
    shard_dir = _target(tmp_path)
    head = _touch(tmp_path / "Flash-Next-MTP-Q8_0" / "mtp-ok-Flash-Next-Q8_0.gguf")
    _touch(tmp_path / "Flash-Next-mmproj" / "Flash-Next-BF16.gguf")
    assert QWEN4_EXP_GGUF.resolve_speculative_mtp_draft_model(str(shard_dir)) == head.resolve()
    shard = next(shard_dir.glob("*.gguf"))
    assert QWEN4_EXP_GGUF.resolve_speculative_mtp_draft_model(str(shard)) == head.resolve()


def test_nearest_location_wins_and_invalid_files_are_skipped(tmp_path, contract) -> None:
    shard_dir = _target(tmp_path)
    _touch(tmp_path / "Flash-Next-MTP-Q8_0" / "mtp-ok-far.gguf")
    _touch(shard_dir / "mtp-broken.gguf")
    near = _touch(shard_dir.parent / "MTP" / "mtp-ok-near.gguf")
    assert QWEN4_EXP_GGUF.resolve_speculative_mtp_draft_model(str(shard_dir)) == near.resolve()


def test_a_head_of_another_width_belongs_to_another_model(tmp_path, contract, monkeypatch) -> None:
    def load(path):
        wide = "wide" in Path(path).name
        return SimpleNamespace(path=Path(path), metadata={
            "general.architecture": "qwen4exp", "qwen4exp.embedding_length": 4096 if wide else 2048})

    monkeypatch.setattr(gguf, "load_gguf_index", load)
    shard_dir = _target(tmp_path)
    _touch(shard_dir / "mtp-ok-wide.gguf")
    assert QWEN4_EXP_GGUF.resolve_speculative_mtp_draft_model(str(shard_dir)) is None
    head = _touch(tmp_path / "Other-MTP" / "mtp-ok-own.gguf")
    assert QWEN4_EXP_GGUF.resolve_speculative_mtp_draft_model(str(shard_dir)) == head.resolve()


def test_no_valid_head_is_not_an_error(tmp_path, contract) -> None:
    shard_dir = _target(tmp_path)
    _touch(tmp_path / "Other-MTP" / "mtp-broken.gguf")
    assert QWEN4_EXP_GGUF.resolve_speculative_mtp_draft_model(str(shard_dir)) is None
    assert QWEN4_EXP_GGUF.resolve_speculative_mtp_draft_model(str(tmp_path / "missing")) is None


class _Plugin:
    name = "plugin"

    def __init__(self, provider=None, head=None):
        self.speculative_mtp_provider = provider
        self._head = head
        self.discovered = 0

    def resolve_speculative_mtp_draft_model(self, model):
        self.discovered += 1
        return self._head


def _owner(plugin, *, provider=None, draft_model=None, mode=None):
    return llm._resolve_speculative_owner(
        provider=provider, draft_model=draft_model, model_plugin=plugin,
        model="target", speculative_mtp_serving=mode,
    )


def test_draft_model_alone_takes_the_plugin_provider() -> None:
    assert _owner(_Plugin("qwen4_exp_mtp"), draft_model="head.gguf") == (
        "qwen4_exp_mtp", "head.gguf",
    )
    with pytest.raises(ValueError, match="declares no MTP provider"):
        _owner(_Plugin(None), draft_model="head.gguf")


def test_discovery_attaches_the_head_unless_mtp_serving_is_off() -> None:
    plugin = _Plugin("qwen4_exp_mtp", head="/models/head.gguf")
    assert _owner(plugin) == ("qwen4_exp_mtp", "/models/head.gguf")
    assert _owner(plugin, mode="auto") == ("qwen4_exp_mtp", "/models/head.gguf")
    off = _Plugin("qwen4_exp_mtp", head="/models/head.gguf")
    assert _owner(off, mode="off") == (None, None)
    assert off.discovered == 0, "an off server must not load an MTP head"
    assert _owner(_Plugin("qwen4_exp_mtp", head=None)) == (None, None)
    assert _owner(_Plugin(None, head="/models/head.gguf")) == (None, None)


@pytest.mark.parametrize(("named", "found", "own_mtp", "serves"), [
    ("dflash", None, False, "dflash"), (None, "dflash", False, "dflash"),
    # A head found for a model that drafts with it itself belongs to its MTP route.
    (None, "qwen4_exp_mtp", True, None), (None, None, False, None),
])
def test_which_drafter_serves_speculative_requests(monkeypatch, named, found, own_mtp, serves) -> None:
    monkeypatch.setattr(llm.LLM, "supports_speculative_mtp", property(lambda self: own_mtp))
    engine = llm.LLM.__new__(llm.LLM)
    engine.speculative_provider, engine._attached_provider = named, found
    assert engine.independent_speculative_provider == serves


def test_explicit_pair_is_used_as_given() -> None:
    plugin = _Plugin("qwen4_exp_mtp", head="/models/head.gguf")
    assert _owner(plugin, provider="dflash", draft_model="d") == ("dflash", "d")
    assert plugin.discovered == 0


TARGET = SimpleNamespace(hidden_size=2048, vocab_size=512, layer_types=("gdn", "gdn", "gdn", "qsa") * 2)
# Files that say DFlash2 and cannot draft for the target.
ODD_DRAFTERS = {
    "dflash-another-block.gguf": {"dflash.block_size": 16},
    "dflash-another-feature.gguf": {"dflash.target_feature": "hidden"},
    "dflash-layers-past-the-end.gguf": {"dflash.target_layers": [2, 9]},
    "dflash-mask-past-the-end.gguf": {"tokenizer.ggml.mask_token_id": 512},
    "dflash-one-window-short.gguf": {"dflash.attention.sliding_window_pattern": [True]},
    "dflash-without-a-window.gguf": {"dflash.attention.sliding_window": None},
    "dflash-without-a-tensor.gguf": {"without": "blk.1.attn_q.weight"},
    "dflash-of-another-vocabulary.gguf": {"vocab": 600},
    "dflash-of-another-format.gguf": {"format": "Q2_K"},
}


def drafter_header(*, path=None, without=None, vocab=512, format="BF16", **changes):
    """The header of a two-layer DFlash2 file for ``TARGET``."""

    metadata = {
        "general.architecture": "dflash", "dflash.block_count": 2, "dflash.block_size": 8,
        "dflash.embedding_length": 2048, "dflash.feed_forward_length": 6144, "dflash.attention.head_count": 16,
        "dflash.attention.head_count_kv": 2, "dflash.attention.key_length": 128, "dflash.attention.value_length": 128,
        "dflash.rope.dimension_count": 128, "dflash.rope.freq_base": 1e7, "dflash.conv_group_size": 16,
        "dflash.conv_kernel_size": 2, "dflash.selector_rank": 256, "dflash.selector_top_k": 16,
        "dflash.attention.causal": True, "dflash.attention.layer_norm_rms_epsilon": 1e-6,
        "dflash.target_layers": [2, 5], "dflash.target_feature": "hc_mixed", "dflash.attention.sliding_window": 2048,
        "dflash.attention.sliding_window_pattern": [True, True], "tokenizer.ggml.mask_token_id": 500, **changes}
    shapes = {
        "fc": (2048, 4096), "enc.output_norm": (2048,), "output_norm": (2048,), "selector_hidden": (256, 2048),
        "selector_predecessor": (vocab, 256), "selector_successor": (vocab, 256)}
    for layer in range(2):
        shapes |= {f"blk.{layer}.{name}": shape for name, shape in {
            "attn_norm": (2048,), "ffn_norm": (2048,), "attn_q_norm": (128,), "attn_k_norm": (128,),
            "attn_q": (2048, 2048), "attn_k": (256, 2048), "attn_v": (256, 2048), "attn_output": (2048, 2048),
            "ffn_gate": (6144, 2048), "ffn_up": (6144, 2048), "ffn_down": (2048, 6144),
            "attn_conv_proj": (512, 2048), "ffn_conv_proj": (512, 2048)}.items()}
    shapes = {f"{name}.weight": shape for name, shape in shapes.items()}
    shapes |= {f"blk.{layer}.{side}_conv_base": (2, 2, 2048) for layer in range(2) for side in ("attn", "ffn")}
    return SimpleNamespace(path=path, metadata={k: v for k, v in metadata.items() if v is not None}, tensors=tuple(
        SimpleNamespace(name=name, shape=shape, ggml_type_name=format)
        for name, shape in shapes.items() if name != without))


@pytest.mark.parametrize("name", ODD_DRAFTERS)
def test_a_drafter_that_does_not_fit_is_passed_over_unless_it_is_named(tmp_path, headers, name) -> None:
    shard_dir = _target(tmp_path)
    head = _touch(shard_dir.parent / "MTP" / "mtp-ok.gguf")
    odd = _touch(shard_dir.parent / "MTP" / name)

    def owner(**options):
        return llm._resolve_speculative_owner(**{**dict(
            provider=None, draft_model=None, model_plugin=QWEN4_EXP_GGUF, model=str(shard_dir),
            speculative_mtp_serving=None, backend="hip_gfx1151"), **options})

    assert owner() == ("qwen4_exp_mtp", str(head.resolve()))
    # A named file goes to the loader, which says what is wrong with it.
    assert owner(draft_model=str(odd)) == ("qwen4_exp_dflash2", str(odd))
    with pytest.raises(ValueError, match="DFlash2"):
        qwen4_dflash2_contract(gguf.load_gguf_index(odd), TARGET)
    fitting = _touch(shard_dir.parent.parent / "DFlash2" / "dflash-model.gguf")
    assert owner() == ("qwen4_exp_dflash2", str(fitting.resolve()))


@pytest.mark.parametrize("format", ["F32", "F16", "BF16", "Q8_0", "Q6_K", "Q5_K", "Q4_K", "IQ4_XS"])
def test_a_drafter_may_have_any_format_that_can_be_unpacked(format) -> None:
    config, sources = qwen4_dflash2_contract(drafter_header(format=format), TARGET)
    assert config.block_size == 8 and sources["fc.weight"] == "fc.weight"


def test_the_most_precise_of_several_drafters_is_used(tmp_path, headers) -> None:
    folder = _target(tmp_path).parent / "DFlash2"
    for name, size in (("dflash-Q4_K_M.gguf", 10), ("dflash-Q6_K.gguf", 30), ("dflash-Q8_0.gguf", 20)):
        _touch(folder / name).write_bytes(bytes(size))
    found = QWEN4_EXP_GGUF.resolve_block_draft(str(folder.parent / "UD-Q4_K_XL"), backend="hip_gfx1151")
    assert found is not None and found.name == "dflash-Q6_K.gguf"


@pytest.fixture
def headers(monkeypatch):
    """Describe a file by its name: ``dflash*`` is a block drafter."""

    def load(path):
        name = Path(path).name
        if not Path(path).exists():
            raise FileNotFoundError(path)
        if name.startswith("dflash"):
            return drafter_header(path=Path(path), **ODD_DRAFTERS.get(name, {}))
        return SimpleNamespace(path=Path(path), metadata={"general.architecture": "qwen4exp"})

    monkeypatch.setattr(gguf, "load_gguf_index", load)
    monkeypatch.setattr(qwen4_exp_gguf, "qwen4_exp_gguf_config_from_metadata", lambda info: TARGET)
    monkeypatch.setattr(
        mtp_gguf, "validate_qwen4_exp_mtp_gguf",
        lambda infos, *, layout: SimpleNamespace(passed=infos[0].path.name.startswith("mtp-ok")))


def test_a_shipped_block_drafter_is_used_where_it_is_faster_or_alone(tmp_path, headers) -> None:
    shard_dir = _target(tmp_path)
    head = _touch(shard_dir.parent / "MTP" / "mtp-ok.gguf")
    block = _touch(shard_dir.parent / "MTP" / "dflash-model.gguf")

    def owner(backend, **options):
        return llm._resolve_speculative_owner(**{**dict(
            provider=None, draft_model=None, model_plugin=QWEN4_EXP_GGUF, model=str(shard_dir),
            speculative_mtp_serving=None, backend=backend), **options})

    assert owner("hip_gfx1100") == ("qwen4_exp_mtp", str(head.resolve()))
    assert owner("hip_gfx1151") == ("qwen4_exp_dflash2", str(block.resolve()))
    assert owner("hip_gfx1151", speculative_mtp_serving="off") == (None, None)
    assert owner("hip_gfx1100", speculative_mtp_serving="off") == (None, None)
    # A named file brings its own provider.
    assert owner("hip_gfx1151", draft_model=str(head)) == ("qwen4_exp_mtp", str(head))
    assert owner("hip_gfx1100", draft_model=str(head)) == ("qwen4_exp_mtp", str(head))
    head.unlink()
    assert owner("hip_gfx1100") == ("qwen4_exp_dflash2", str(block.resolve()))
    assert owner("hip_gfx1151") == ("qwen4_exp_dflash2", str(block.resolve()))
    # A folder of its own is found like one named MTP.
    head = _touch(shard_dir.parent / "MTP" / "mtp-ok.gguf")
    block.unlink()
    assert owner("hip_gfx1151") == ("qwen4_exp_mtp", str(head.resolve()))
    block = _touch(shard_dir.parent.parent / "DFlash2" / "dflash-model.gguf")
    assert owner("hip_gfx1151") == ("qwen4_exp_dflash2", str(block.resolve()))
