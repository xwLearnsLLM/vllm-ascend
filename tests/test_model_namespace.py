"""The model dimension: ``models/<model>/<op>/`` in every tree, ``flashinfer.<model>`` outside.

An operator owned by a model is declared, implemented and compiled under a
directory that model owns, instead of being filed by generic domain. Nothing in
the framework names a model -- the directory level is the declaration -- so
standing up the next one is its directories plus its own sources.

This is the one script here that checks structure rather than numerics; the
operator scripts under ``operators/`` are unchanged by it.
"""

from pathlib import Path

import pytest

from flashinfer.operators.authoring import discover, discover_implementations
from flashinfer.operators.catalog import entries, models, module_path
from flashinfer.operators.implementation import ImplementationDefinition, implementation_entries
from flashinfer.runtime import Backend, SchemaError

ROOT = Path(__file__).resolve().parents[1]
MIGRATED = "deepseek_v4_1.mega_gate"


def test_the_catalog_carries_the_model_and_derives_its_module():
    (record,) = [r for r in entries() if r["op"] == MIGRATED]
    assert record["model"] == "deepseek_v4_1" and record["domain"] == record["model"]
    assert record["module"] == module_path(record)
    assert record["module"] == "flashinfer.operators.models.deepseek_v4_1.mega_gate.operator"
    assert "deepseek_v4_1" in models()


def test_every_tree_carries_the_operator_under_the_model_directory():
    """Definition, backend and device sources agree on one relative path."""
    (operator,) = [o for _, o in discover(ROOT) if o.op == MIGRATED]
    relative = operator.relative_directory
    assert relative == "models/deepseek_v4_1/mega_gate"
    assert (ROOT / "flashinfer/operators" / relative / "operator.py").is_file()
    assert (ROOT / "flashinfer/ascendc" / relative / "implementation.py").is_file()
    declarations = [d for _, _, d in discover_implementations(ROOT) if d.op == MIGRATED]
    assert declarations, "the migrated operator lost its implementations"
    for declaration in declarations:
        # The model is the domain, so it names the kernel. "models" is a
        # filesystem level and deliberately stays out of the identity. The
        # prefix is the declaration's own backend, so a second backend may
        # claim the same operator without this assertion being rewritten.
        assert declaration.kernel_id.startswith(declaration.backend.value + "/deepseek_v4_1/mega_gate/")
    native_declarations = [d for d in declarations if d.backend is Backend.ASCENDC]
    assert native_declarations, "the migrated operator lost its Ascend C implementations"
    for declaration in native_declarations:
        native = declaration.native
        assert native.source_dir == "csrc/kernels/" + relative
        assert (ROOT / native.source_dir / native.build.device).is_file()


def test_the_model_level_does_not_shrink_the_pinned_source_set():
    """Digests cover the tree root for a model operator as for a generic one."""
    pinned = set()
    for record in implementation_entries():
        if record["op"] == MIGRATED and record["backend"] == "ascendc":
            pinned.update(record["files"])
    shared = {"ascendc/" + path.name for path in (ROOT / "flashinfer/ascendc").glob("_*.py")}
    assert shared and shared <= pinned
    (record,) = [r for r in entries() if r["op"] == MIGRATED]
    assert "operators/__init__.py" in record["runtime_files"]


def test_a_model_operator_is_not_reachable_from_the_flat_namespace():
    """flashinfer.<op> would collide once two models ship the same operator."""
    import flashinfer

    assert not hasattr(flashinfer, "mega_gate")
    assert "deepseek_v4_1" in flashinfer.__all__
    assert "mega_gate" in flashinfer.deepseek_v4_1.__all__
    from flashinfer.deepseek_v4_1 import mega_gate

    assert mega_gate is flashinfer.deepseek_v4_1.mega_gate


@pytest.mark.parametrize('name', ['pool_key_indexer', 'pool_key_indexer_metadata'])
def test_hy_v4_model_exports_and_kernel_identity(name):
    import flashinfer
    from flashinfer.hy_v4 import pool_key_indexer, pool_key_indexer_metadata

    assert 'hy_v4' in flashinfer.__all__ and 'models' not in flashinfer.__all__
    assert not hasattr(flashinfer.models, 'hy_v4')
    assert getattr(flashinfer.hy_v4, name) in (pool_key_indexer, pool_key_indexer_metadata)
    assert name in flashinfer.hy_v4.__all__
    assert not hasattr(flashinfer, name) and not hasattr(flashinfer.attention, name)
    (record,) = (r for r in entries() if r['name'] == name and r['model'] == 'hy_v4')
    assert record['op'] == 'hy_v4.' + name
    assert record['module'] == 'flashinfer.operators.models.hy_v4.' + name + '.operator'
    (native,) = (
        d for _, _, d in discover_implementations(ROOT) if d.op == record['op'] and d.backend is Backend.ASCENDC
    )
    assert native.kernel_id == f'ascendc/hy_v4/{name}/native/Ascend950'
    assert native.native.source_dir == 'csrc/kernels/models/hy_v4/' + name


def test_custom_public_entry_is_only_exported_in_its_model_namespace():
    import flashinfer
    from flashinfer.step_v5 import index_region_score

    assert not hasattr(flashinfer, "index_region_score")
    assert not hasattr(flashinfer, "step5")
    assert "step5" not in flashinfer.__all__
    assert "swa_prolog" in flashinfer.step_v5.__all__
    with pytest.raises(ModuleNotFoundError):
        __import__("flashinfer.step5")
    assert "index_region_score" in flashinfer.step_v5.__all__
    assert index_region_score is flashinfer.step_v5.index_region_score


def test_step_v5_irs_has_no_legacy_ascendc_build():
    irs = [
        d
        for _, _, d in discover_implementations(ROOT)
        if d.backend is Backend.ASCENDC
        and d.op in {"attention.index_region_score", "step5.index_region_score", "step_v5.index_region_score"}
    ]
    assert sum(d.native.target_soc == "Ascend950" for d in irs) == 1
    assert all(d.op == "step_v5.index_region_score" for d in irs)
    assert all(d.native.source_dir == "csrc/kernels/models/step_v5/index_region_score" for d in irs)


def test_step_v5_torch_registration_uses_the_model_namespace():
    from flashinfer.operators.runtime import torch_declarations

    declarations = {d.name: d for d in torch_declarations()}
    assert "flashinfer::index_region_score" not in declarations
    assert "flashinfer::step5_index_region_score" not in declarations
    declaration = declarations["flashinfer::step_v5_index_region_score"]
    for legacy in ("mask_mode", "cache_mode", "sort_mode", "max_region_len"):
        assert legacy not in declaration.schema
    assert "int max_num_regions" in declaration.schema

    torch = pytest.importorskip("torch")
    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    assert not hasattr(torch.ops.flashinfer, "index_region_score")
    assert not hasattr(torch.ops.flashinfer, "step5_index_region_score")
    assert torch.ops.flashinfer.step_v5_index_region_score.default is not None


def test_a_generated_declaration_carries_the_model_that_owns_it():
    """flashinfer::<op> would collide once two models ship the same operator."""
    from flashinfer.operators.catalog import definition
    from flashinfer.operators.runtime import torch_declarations

    names = {d.name for d in torch_declarations()}
    owned = [r for r in entries() if r["export"] and r["model"]]
    assert owned, "no model owns a generated declaration"
    for record in owned:
        operator = definition(record["op"])
        assert operator.torch_name == "flashinfer::%s_%s" % (record["model"], record["name"])
        assert {operator.torch_name, operator.torch_name + "_out"} <= names
        assert "flashinfer::" + record["name"] not in names


def test_two_models_declare_lightning_indexer_side_by_side():
    """The two takes differ in semantics and schema; only the model separates them."""
    from flashinfer.operators.runtime import torch_declarations

    declarations = {d.name: d for d in torch_declarations()}
    glm = declarations["flashinfer::glm_v5_lightning_indexer"]
    longcat = declarations["flashinfer::longcat_lightning_indexer"]
    assert glm.schema != longcat.schema
    assert "flashinfer::lightning_indexer" not in declarations

    torch = pytest.importorskip("torch")
    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    assert not hasattr(torch.ops.flashinfer, "lightning_indexer")
    assert torch.ops.flashinfer.glm_v5_lightning_indexer.default is not None
    assert torch.ops.flashinfer.longcat_lightning_indexer.default is not None

    # The model qualifies the Torch name only because torch.ops.flashinfer is
    # one flat table. The call a user writes keeps the model as a namespace.
    import flashinfer

    assert not hasattr(flashinfer, "glm_v5_lightning_indexer")
    assert not hasattr(flashinfer.glm_v5, "glm_v5_lightning_indexer")
    assert flashinfer.glm_v5.lightning_indexer is not flashinfer.longcat.lightning_indexer


def test_same_named_model_schemas_use_distinct_torch_bindings():
    """Both functional and out must resolve the right model's signature and infer hook."""
    torch = pytest.importorskip("torch")
    import flashinfer
    from flashinfer.operators.catalog import definition

    q = torch.empty((1, 8, 4, 128), device="meta", dtype=torch.bfloat16)
    k = q.new_empty((1, 256, 1, 128))
    weights = q.new_empty(q.shape[:-1])
    for model, w, options, width in (
        ("glm_v5", weights, dict(topk_length=16), 16),
        ("longcat", weights.float(), dict(layout_key="BSND", sparse_count=128), 128),
    ):
        call = getattr(flashinfer, model).lightning_indexer
        inputs = (q, k, w)
        outputs = call(*inputs, **options)
        assert outputs[0].shape == (1, 8, 1, width)
        tensors, _, _ = definition(model + ".lightning_indexer").metadata(*inputs, **options)
        assert tensors[-2].shape == outputs[0].shape
        supplied = call(*inputs, out=outputs, **options)
        assert all(x is y for x, y in zip(supplied, outputs))


DECLARATION = """
from flashinfer.operators import OperatorDefinition

OPERATOR = OperatorDefinition(
    name="%s", domain="%s", model="%s", op="%s", description="synthetic"
)
"""

IMPLEMENTATION = """
from flashinfer.operators.implementation import ImplementationDefinition

IMPLEMENTATION = ImplementationDefinition(
    kernel_id="%s/kimi/fused_attention/native/Ascend910B",
    op="kimi.fused_attention",
    backend="%s",
    factory=lambda: None,
)
"""


def _declare(root, relative, body):
    directory = root / relative
    directory.mkdir(parents=True)
    name = "implementation.py" if "ImplementationDefinition" in body else "operator.py"
    (directory / name).write_text(body, encoding="utf-8")
    return directory


def test_a_new_model_is_directories_only(tmp_path):
    """Bringing up kimi edits no framework file; only its directories exist."""
    expected = _declare(
        tmp_path,
        "flashinfer/operators/models/kimi/fused_attention",
        DECLARATION % ("fused_attention", "kimi", "kimi", "kimi.fused_attention"),
    )
    # Every backend reads the same level, so the model owns one directory in
    # each. These are the backends whose directories hold implementations, not
    # every Backend member: the enum also carries source and trust labels that
    # own no tree.
    for backend in ("ascendc", "triton", "cann", "catlass_dsl", "tilelang"):
        _declare(
            tmp_path,
            "flashinfer/%s/models/kimi/fused_attention" % backend,
            IMPLEMENTATION % (backend, backend),
        )
    ((directory, operator),) = discover(tmp_path)
    assert (operator.model, operator.domain, operator.op) == ("kimi", "kimi", "kimi.fused_attention")
    assert operator.relative_directory == "models/kimi/fused_attention" and directory == expected
    declarations = discover_implementations(tmp_path)
    assert {d.backend.value for _, _, d in declarations} == {"ascendc", "triton", "cann", "catlass_dsl", "tilelang"}
    for _, _, declaration in declarations:
        assert isinstance(declaration, ImplementationDefinition) and declaration.op == operator.op


def test_a_model_name_that_disagrees_with_its_directory_is_rejected(tmp_path):
    _declare(
        tmp_path,
        "flashinfer/operators/models/kimi/fused_attention",
        DECLARATION % ("fused_attention", "moonshot", "moonshot", "moonshot.fused_attention"),
    )
    with pytest.raises(SchemaError, match="directory/identity"):
        discover(tmp_path)


def test_a_declaration_directly_under_models_is_rejected(tmp_path):
    """models/<model>/ holds operators; a declaration there would have no model."""
    _declare(tmp_path, "flashinfer/operators/models/kimi", DECLARATION % ("kimi", "kimi", "kimi", "kimi.kimi"))
    with pytest.raises(SchemaError, match="holds operators"):
        discover(tmp_path)
