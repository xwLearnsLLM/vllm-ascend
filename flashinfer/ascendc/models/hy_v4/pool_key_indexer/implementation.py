from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.models.hy_v4.pool_key_indexer.operator import (
    FP8,
    MAX_BATCH,
    MAX_BLOCKS,
    MAX_POOLS,
    MAX_ROWS,
    MAX_TABLE_WIDTH,
    OPERATOR,
    PLAN_WORDS,
    STATUS_SHAPE,
)
from flashinfer.runtime import CapabilityCase, GraphCapability

from .runner import admission, make_runner

IMPLEMENTATION = AscendCImplementation(
    operator=OPERATOR,
    graph_capability=GraphCapability.CAPTURE_SAFE,
    support=Support(
        soc_models=('Ascend950',),
        dtypes=(FP8, 'int32', 'int64', 'float32', 'none'),
        cases=(CapabilityCase(name='fp8_suffix', compute_dtypes=(FP8,)),),
    ),
    build=BuildConfig(
        device='op_kernel/pool_key_indexer.cpp',
        host=('op_host/pool_key_indexer_host.cpp',),
        includes=('include',),
        shared_headers=('csrc/kernels/models/hy_v4/common/pool_key_indexer_plan.h',),
        op_type='FiPoolKeyIndexer',
        tiling='FiPkiTiling',
        task_type='aic_aiv',
        sync_policy='cross_core_flags',
        workspace_bytes='dynamic',  # Keep host sizing for legacy v6 wave/shard schedules.
        compile_options=('-O2', '--cce-auto-sync=off'),
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter('query', 'input', FP8, ('B', 'S', 'H', 128)),
            TensorParameter('pool_key', 'input', FP8, ('N', 'K', 1, 128)),
            TensorParameter('weights', 'input', 'float32', ('B', 'S', 'H')),
            TensorParameter('q_descale', 'input', 'float32', ('B', 'S', 'H')),
            TensorParameter('k_descale', 'input', 'float32', ('N', 'K', 1)),
            TensorParameter('block_table', 'input', 'int32', ('A', 'C')),
            TensorParameter('metadata', 'input', 'int32', (PLAN_WORDS,)),
            TensorParameter('indices', 'output', 'int32', ('B', 'S', 'L')),
            TensorParameter('status', 'output', 'int32', STATUS_SHAPE),
        ),
        attributes=(
            AttributeParameter('mode', 'int64', 4, 1, 2047),
            AttributeParameter('topk', 'int64', 2048, 512, 2048),
        ),
        dimensions=tuple(
            ShapeConstraint(name, 1, maximum, 1)
            for name, maximum in [
                ('B', MAX_BATCH),
                ('S', MAX_BATCH * MAX_ROWS),  # TND query is passed as [1, total_rows, H, 128].
                ('H', 64),
                ('N', MAX_BLOCKS),
                ('K', MAX_BATCH * MAX_POOLS),  # Dense TND is passed as [1, total_pools, 1, 128].
                ('C', MAX_TABLE_WIDTH),
                ('A', MAX_BATCH),
                ('L', 2048),
            ]
        ),
        dtype_signatures=((FP8, FP8, 'float32', 'float32', 'float32') + ('int32',) * 4,),
    ),
    admission=admission,
    runner_factory=make_runner,
)
