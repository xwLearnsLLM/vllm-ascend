"""Compile with CATLASS and launch on the calling TorchNPU stream."""

from threading import Lock


class CatlassMixedQuantSparseFlashMlaRunner:
    """Forward the SWA/CSA Tensor ABI to the CATLASS kernel.

    The kernel prefers a verified AOT artifact and falls back to CATLASS JIT
    when available; every launch is submitted on the current TorchNPU stream.
    The runner only rebuilds keyword arguments from the declared order.
    """

    def __init__(self, _descriptor):
        self._lock = Lock()

    @staticmethod
    def _inputs(
        q,
        ori_kv,
        cmp_kv,
        cmp_sparse_indices,
        ori_block_table,
        cmp_block_table,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_q,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_topk_length,
        sinks,
        ori_topk_length,
    ):
        return (
            q,
            ori_kv,
            cmp_kv,
            cmp_sparse_indices,
            ori_block_table,
            cmp_block_table,
            cu_seqlens_q,
            cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv,
            seqused_q,
            seqused_ori_kv,
            seqused_cmp_kv,
            cmp_topk_length,
            sinks,
            ori_topk_length,
        )

    @staticmethod
    def _options(
        cmp_ratio,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
        layout_q,
        layout_kv,
        softmax_scale,
        topk_value_mode=1,
        return_softmax_lse=False,
    ):
        return {
            "cmp_ratio": int(cmp_ratio),
            "ori_mask_mode": int(ori_mask_mode),
            "cmp_mask_mode": int(cmp_mask_mode),
            "ori_win_left": int(ori_win_left),
            "ori_win_right": int(ori_win_right),
            "layout_q": str(layout_q),
            "layout_kv": str(layout_kv),
            "softmax_scale": None if softmax_scale is None else float(softmax_scale),
            "topk_value_mode": int(topk_value_mode),
            "return_softmax_lse": bool(return_softmax_lse),
        }

    @staticmethod
    def _lse_with_max(return_softmax_lse, lse):
        """扩展 lse 输出约定：预分配 [2, T, H] 缓冲时同时写回 max_logits 与 lse。"""
        return bool(return_softmax_lse and lse is not None and lse.dim() == 3 and int(lse.shape[0]) == 2)

    @staticmethod
    def _prepare(inputs, options, out, lse_with_max):
        q, *rest = inputs
        ori_kv = inputs[1]
        if ori_kv is None or int(ori_kv.shape[-1]) != 528:
            raise ValueError("mixed_quant_sparse_flash_mla only supports 528-byte ori_kv records")
        from .kernels import prepare_run_records

        run_options = dict(options)
        want_lse = bool(run_options.pop("return_softmax_lse", False))
        return prepare_run_records(
            q,
            out=out,
            **dict(
                zip(
                    (
                        "ori_kv",
                        "cmp_kv",
                        "cmp_sparse_indices",
                        "ori_block_table",
                        "cmp_block_table",
                        "cu_seqlens_q",
                        "cu_seqlens_ori_kv",
                        "cu_seqlens_cmp_kv",
                        "seqused_q",
                        "seqused_ori_kv",
                        "seqused_cmp_kv",
                        "cmp_topk_length",
                        "sinks",
                        "ori_topk_length",
                    ),
                    rest,
                ),
                **run_options,
                return_softmax_lse=want_lse,
                lse_with_max=bool(want_lse and lse_with_max),
            ),
        )

    def __call__(
        self,
        q,
        ori_kv,
        cmp_kv,
        cmp_sparse_indices,
        ori_block_table,
        cmp_block_table,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_q,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_topk_length,
        sinks,
        ori_topk_length=None,
        out=None,
        lse=None,
        *,
        cmp_ratio,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
        layout_q,
        layout_kv,
        softmax_scale,
        topk_value_mode=1,
        return_softmax_lse=False,
    ):
        import torch

        try:
            from catlass import tla  # noqa: F401
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError("CATLASS requires ascend-catlass. Install the 'catlass' extra.") from error

        inputs = self._inputs(
            q,
            ori_kv,
            cmp_kv,
            cmp_sparse_indices,
            ori_block_table,
            cmp_block_table,
            cu_seqlens_q,
            cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv,
            seqused_q,
            seqused_ori_kv,
            seqused_cmp_kv,
            cmp_topk_length,
            sinks,
            ori_topk_length,
        )
        options = self._options(
            cmp_ratio,
            ori_mask_mode,
            cmp_mask_mode,
            ori_win_left,
            ori_win_right,
            layout_q,
            layout_kv,
            softmax_scale,
            topk_value_mode=topk_value_mode,
            return_softmax_lse=return_softmax_lse,
        )
        lse_with_max = self._lse_with_max(return_softmax_lse, lse)

        def _result(prepared):
            if return_softmax_lse and lse is not None and lse.numel() > 0:
                if lse_with_max:
                    # 扩展契约：[2, T, H]，[0]=max_logits，[1]=lse，与 FlashMLA prefill 返回顺序一致。
                    lse[0].copy_(prepared.max_logits)
                    lse[1].copy_(prepared.lse)
                else:
                    lse.copy_(prepared.lse)
            if out is not None:
                return (out, lse) if return_softmax_lse else out
            if return_softmax_lse:
                return prepared.output, prepared.lse
            return prepared.output

        with torch.npu.device(q.device):
            with self._lock:
                # Preparing already launches once. Keep the plan local so the
                # registry's long-lived runner cannot pin the previous layer.
                return _result(self._prepare(inputs, options, out, lse_with_max))
