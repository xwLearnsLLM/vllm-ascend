from itertools import product
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.recipe import TensorParameter
from flashinfer.runtime import CapabilityCase, GraphCapability
from flashinfer.operators.author_api import DimRange, Support
from flashinfer.operators.models.hy_v4.pool_key_indexer.operator import MAX_POOLS, MAX_ROWS
from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata.operator import OPERATOR

IMPLEMENTATION = AscendCImplementation(
    operator=OPERATOR,
    graph_capability=GraphCapability.CAPTURE_SAFE,
    support=Support(
        soc='Ascend950',
        dtypes=('int64', 'int32'),
        layout='ND',
        contiguous=True,
        cases=(CapabilityCase(name='suffix_plan', compute_dtypes=('int64', 'int32')),),
        dimensions={'Q': DimRange(1, 257), 'K': DimRange(1, 257), 'B': DimRange(1, 256), 'P': DimRange(2176, 2176)},
    ),
    build=BuildConfig(
        device='op_kernel/pool_key_indexer_metadata.cpp',
        host=('op_host/pool_key_indexer_metadata_host.cpp',),
        op_type='FiPoolKeyIndexerMetadata',
        tiling='FiPkiMetadataTiling',
        includes=('include',),
        shared_headers=('csrc/kernels/models/hy_v4/common/pool_key_indexer_plan.h',),
        task_type='aiv_only',
        sync_policy='compiler_default',
        workspace_bytes=0,
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter('seqused_q', 'input', 'int64', ('Q',)),
            TensorParameter('seqused_k', 'input', 'int64', ('K',)),
            TensorParameter('pool_tail_k', 'input', 'int64', ('B',)),
            TensorParameter('plan', 'output', 'int32', ('P',)),
        ),
        attributes=(
            AttributeParameter('max_seqlen_q', 'int64', 4096, 1, MAX_ROWS),
            AttributeParameter('max_seqlen_k', 'int64', 2048, 0, MAX_POOLS),
            AttributeParameter('length_mask', 'int64', 0, 0, 2**30 - 1),
        ),
        dtype_signatures=tuple((*s, 'int32') for s in product(('int64', 'int32'), repeat=3)),
    ),
)
