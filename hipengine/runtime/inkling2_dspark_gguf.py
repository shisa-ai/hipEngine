"""Construct an Inkling DSpark draft with resident GGUF projections."""

from contextlib import contextmanager
from functools import partial

from hipengine.loading.gguf import GGUFReader
from hipengine.loading.inkling2_dspark_gguf import Inkling2DSparkGGUFWeights
from hipengine.loading.inkling2_dspark_gguf_device import Inkling2DSparkDeviceProjections
from hipengine.runtime.inkling2_device_draft_kv import Inkling2DeviceDraftKV
from hipengine.runtime.inkling2_mini_dspark import Inkling2DSpark


@contextmanager
def open_inkling2_dspark_gguf(target, draft_path, *, backend, runtime, blas, resident=False):
    weights = Inkling2DSparkGGUFWeights(GGUFReader(draft_path), target.mapping)
    draft = Inkling2DSpark(target, weights, weights.config)
    with Inkling2DSparkDeviceProjections(weights, backend=backend, runtime=runtime, blas=blas) as projection:
        draft.project = partial(projection.project, pinned=True)
        draft.project_many = partial(projection.project_many, pinned=True)
        if resident:
            draft.project_taps = projection.tap_projector(draft.fuse)
            draft.draft_body = projection.transformer()
            if draft.draft_body is not None:
                draft.kv_factory = partial(Inkling2DeviceDraftKV, runtime=runtime, attend=None)
                if target.projection.optional_residual_kernel('greedy') is not None:
                    select = partial(target.projection.greedy_head_device, cap=target.config['final_logit_softcapping'])
                    draft.single_proposal = projection.single_proposal(select)
                    draft.proposal_chain = projection.proposal_chain(select, target.config['final_logit_softcapping'])
        yield draft
