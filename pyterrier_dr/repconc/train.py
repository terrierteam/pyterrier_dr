"""Trainer for RepCONC (Zhan et al., WSDM'22).

Implements the paper's two-stage training of learnable product quantizers
with constrained (Sinkhorn) clustering:

* **Stage 1** (:meth:`RepCONCTrainer.train_stage1`) jointly optimises the
  (bi)encoder and the PQ centroids on *text triples*, minimising the
  ranking loss on quantised documents plus the (weighted) clustering loss
  (paper Eqs. 8-10), with Sinkhorn-constrained assignments. All batch
  documents are quantised in a *single* Sinkhorn batch (official
  behaviour). With ``candidate_scope="official"`` the objective matches
  the official ``compute_contrastive_loss``: the candidate *population* is
  every document of the batch (in-batch positives, explicit negatives and
  mined hard negatives of *all* rows); documents that are positives of the
  query (training qrels) or duplicates of another candidate are masked
  out; and the dynamic top-k keeps, per query, its positive plus the
  ``hardneg_topk`` hardest candidates of the *entire* population (the
  official ``dynamic_topk_hard_negative`` — in-batch positives of other
  rows are fair game as negatives). Hard negatives are the top-``pool``
  warm-up retrieval per query (the official ``run_extract_hardneg``
  convention), sampled down to ``hardneg_per_query`` per training row.
  ``candidate_scope`` also offers the pre-official behaviours for
  ablations: ``"own"`` (default: in-batch positives + the row's own
  negatives, top-k over the row's own block) and ``"batch"`` (the official
  population with no dynamic reduction).
  With ``use_gradcache=True`` the step runs in the official's GradCache
  mode: the ranking batch is decoupled from the encoder forward batch
  (``cache_chunk_size``), so batches far beyond what a single autograd
  graph fits can be trained; the clustering loss then uses the official's
  per-chunk mean.
* **Stage 2** (:meth:`RepCONCTrainer.train_stage2`) fine-tunes with *fixed*
  document codes (argmin under the stage-1 centroids) and dynamic negatives
  retrieved from the current PQ index (the paper's optional second stage,
  which the official code implements as ``finetune_jpq``).

Afterwards, :meth:`RepCONCTrainer.repconc_index` materialises a searchable
:class:`~pyterrier_dr.repconc.index.RepCONCIndex` (ADC, optional IVF).

Conventions and documented deviations:

* The fixed OPQ rotation and initial centroids come from a warm-up that
  reuses :class:`pyterrier_dr.jpq.pq.ProductQuantizerFAISSIndexPQOPQ`
  (the official warm-up does the same: faiss OPQ+PQ on a corpus sample).
* Stage-1 validation (when ``corpus_texts`` and eval data are provided) is
  run on a *small candidate corpus*: the union of the top-``valid_topk``
  warm-up retrievals for the validation queries (the official
  ``4_gen_valid_set.sh`` convention). At every validation that corpus is
  re-encoded with the *current* encoder and re-assigned to the *current*
  centroids — the warm-up vectors/codes become stale as training
  progresses, and validating with them biases early stopping (the official
  code re-encodes its small valid corpus each eval). Without ``corpus_texts``
  (or in stage 2, where codes are fixed by design) the full corpus with
  the stage-fixed codes is validated instead.
* Final index codes are the *unconstrained* argmin assignments (the official
  evaluation loads the model with ``use_constraint=False``); the constraint
  is applied only during training.
* :meth:`RepCONCTrainer.repconc_index` re-encodes the corpus with the
  trained document encoder when ``corpus_text`` is provided (the official
  convention); otherwise the :class:`~pyterrier_dr.flex.flex.FlexIndex`
  vectors (from the *pre-training* encoder) are used, as FlexIndex stores
  vectors, not text.
* The CLI default clustering-loss weight is ``1e-4`` (the official script's
  ``mse_loss_weight``); the trainer API default remains
  :func:`pyterrier_dr.repconc.losses.paper_lambda` (paper §4.1: 0.05 for
  M=48/32/24). The paper itself warns that a too-large lambda lets the MSE
  loss dominate the training process and harm ranking effectiveness.
* Learning rates default to the paper's (§4.1: encoder 5e-6, centroids
  2e-4 for stage 1); the official script uses 2e-5 / 5e-4 (stage 1) and
  2e-6 / 2e-5 (stage 2) — all overridable. Stage 2 trains the query side
  and the centroids; the document encoder is frozen by construction (stage-2
  document vectors are never re-encoded, so it has no gradient path).
* No GradCache (the official implementation uses it for memory); the
  straight-through gradient policy (paper Eqs. 9-10) is applied directly.
"""

import atexit
import hashlib
import logging
import math
import os
import shutil
import tempfile
import time
from typing import Iterable, Literal

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import pyterrier as pt
from ir_measures import RR, Recall, nDCG

from pyterrier_dr import FlexIndex
from pyterrier_dr.biencoder import BiEncoder
from pyterrier_dr.flex.core import IndexingMode
from pyterrier_dr.jpq.data import prepare_validation_data
from pyterrier_dr.jpq.pq import ProductQuantizerFAISSIndexPQOPQ
from pyterrier_dr.jpq.utils import code_type_from_Ks, timer
from pyterrier_dr.util import ensure_faiss_omp_compat, infer_device

from .checkpointing import _load_checkpoint, _save_checkpoint
from .data import get_dataloader, normalize_stage1, normalize_stage2
from .index import RepCONCIndex
from .ivf import pack_pq_codes, unpack_pq_codes
from .losses import clustering_loss, paper_lambda, ranking_loss, straight_through
from .model import RepCONCModel
from .pq import RepCONCPQ
from .retriever import RepCONCRetrieverPQ

logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S', force=True)
logger = logging.getLogger(__name__)


def _argmin_codes_np(x_rot: np.ndarray, centroids: np.ndarray,
                     batch_size: int = 250_000) -> np.ndarray:
    """L2-argmin PQ codes for rotated vectors.

    The same assignment as
    :meth:`pyterrier_dr.repconc.pq.RepCONCPQ.quantize` with
    ``use_constraint=False`` (the mode used for final index codes).

    Implemented with a faiss :class:`faiss.IndexPQ` whose codebook is set to
    ``centroids`` and whose ``sa_encode`` is the exact (non-ADC) per-subspace
    nearest-centroid encoder: ~13x faster than a numpy einsum over the full
    corpus, with identical assignments (verified to match to float32
    precision; only sub-epsilon distance ties can differ).
    """
    ensure_faiss_omp_compat()
    N, d = x_rot.shape
    M, K, dsub = centroids.shape
    nbits = int(round(math.log2(K)))
    if 2 ** nbits != K:
        raise ValueError(f"number of centroids K={K} must be a power of 2")
    index = faiss.IndexPQ(d, M, nbits, faiss.METRIC_L2)
    index.is_trained = True
    faiss.copy_array_to_vector(np.ascontiguousarray(centroids, dtype=np.float32).reshape(-1),
                               index.pq.centroids)
    # NB: faiss's sa_encode stores nbits<8 codes bit-packed (code_size =
    # ceil(M*nbits/8) bytes per vector) and nbits>8 codes as two bytes per
    # code, so the raw chunk must be expanded to [b, M] before it fits the
    # output buffer (only nbits == 8 is returned as [b, M] uint8 directly).
    codes = np.empty((N, M), dtype=code_type_from_Ks(K))
    for i in range(0, N, batch_size):
        chunk = index.sa_encode(np.ascontiguousarray(x_rot[i:i + batch_size]))
        if nbits < 8:
            chunk = unpack_pq_codes(chunk, M, nbits)
        elif nbits > 8:
            chunk = np.ascontiguousarray(chunk).view(np.uint16)
        codes[i:i + batch_size] = chunk
    return codes


def _build_qrels_by_qid(items: list[dict]) -> dict[str, set[str]] | None:
    """``qid -> set of positive docnos`` (the training qrels) from stage-1
    items, or None if the items carry no ``pos_docno``."""
    if not any("pos_docno" in it for it in items):
        return None
    out: dict[str, set[str]] = {}
    for it in items:
        qid = it.get("qid")
        if qid is not None and "pos_docno" in it:
            out.setdefault(qid, set()).add(it["pos_docno"])
    return out


def _hardneg_topk_mask(sims: torch.Tensor, mask: torch.Tensor,
                       hard_cols: list[list[int]], k: int | None) -> torch.Tensor:
    """Keep, per row, only the top-``k`` mined hard-negative candidates
    (the official ``dynamic_topk_hard_negative`` mechanism).

    ``sims`` is ``[Ntot, B]`` (doc x query), ``mask`` the static candidate
    mask of the same shape, and ``hard_cols[b]`` the flat document indices of
    row ``b``'s hard-negative block. The top-k selection is made on the
    *detached* similarities (as in the official code) and only intersects the
    returned mask, so already-inactive candidates stay inactive.
    """
    if k is None or k <= 0:
        return mask
    out = None
    for b, cols in enumerate(hard_cols):
        if not cols:
            continue
        if out is None:
            out = mask.clone()
        kk = min(k, len(cols))
        keep = torch.zeros(len(cols), dtype=torch.bool, device=sims.device)
        keep[sims[cols, b].detach().topk(kk).indices] = True
        out[cols, b] &= keep
    return mask if out is None else out


def _stage1_dynamic_topk_mask(sims: torch.Tensor, mask: torch.Tensor,
                              labels: torch.Tensor, k: int | None) -> torch.Tensor:
    """Keep, for each query, only its positive and the top-``k`` hardest
    *active* non-positive candidates — the official
    ``dynamic_topk_hard_negative`` mechanism applied to the **entire
    cross-batch candidate population** (not just the row's own block): the
    selected negatives are the hardest among all of the batch's in-batch
    positives, explicit negatives and mined hard negatives.

    ``sims`` is ``[Ntot, B]`` (doc x query), ``mask`` the static candidate
    mask (already false-negative/duplicate masked) of the same shape, and
    query ``b``'s positive sits at (row ``labels[b]``, column ``b``) —
    NB the transposed layout of the official code's ``[B, N]`` matrix.
    The top-k selection is made on the *detached* similarities (as in the
    official code); already inactive candidates stay inactive.
    """
    if k is None or k <= 0:
        return mask
    B = sims.shape[1]
    Ntot = sims.shape[0]
    if min(k, Ntot - 1) < 1:
        return mask  # no non-positive candidates to reduce
    rows = torch.arange(B, device=sims.device)
    neg_sims = sims.detach().clone()
    neg_sims.masked_fill_(~mask, -10000.0)
    neg_sims[labels, rows] = -10000.0      # deactivate each query's positive
    keep = torch.zeros_like(mask)
    keep.scatter_(0, neg_sims.topk(min(k, Ntot - 1), dim=0).indices, True)
    keep[labels, rows] = True              # the positive stays active
    return mask & keep


def _get_rng_state_all():
    """The RNG state of the CPU plus all CUDA devices (the state GradCache
    saves/restores so the phase-A and phase-C dropout masks match). On
    CPU-only machines (tests) this is just the CPU state."""
    if torch.cuda.is_available():
        return torch.cuda.random.get_rng_state_all()
    return torch.random.get_rng_state()


def _set_rng_state_all(state) -> None:
    """Inverse of :func:`_get_rng_state_all`."""
    if torch.cuda.is_available():
        torch.cuda.random.set_rng_state_all(state)
    else:
        torch.random.set_rng_state(state)


class RepCONCTrainer:
    """Trainer for RepCONC (Zhan et al., WSDM'22).

    Expects an existing :class:`~pyterrier_dr.flex.flex.FlexIndex` of document
    vectors (from the pre-training encoder) and a :class:`BiEncoder`. It
    warms up OPQ+PQ on a corpus sample, then trains per
    :meth:`train_stage1` / :meth:`train_stage2`. After fitting, call
    :meth:`repconc_index` to build a searchable :class:`RepCONCIndex`.

    Args:
        biencoder (BiEncoder): the query/document encoder. Must implement
            :meth:`BiEncoder.encode_queries_torch` and
            :meth:`BiEncoder.encode_docs_torch` (with gradients) for training.
        index (FlexIndex): the dense document index (provides the document
            vectors and docnos used for the warm-up and for building the
            final index).
        M (int): number of subspaces. The embedding dimension must be
            divisible by this. Defaults to 8.
        nbits (int): bits per subspace code (codebook size ``2**nbits``).
            Defaults to 8.
        device (str | torch.device | None): device. If None, CUDA if
            available, else CPU.
        sk_epsilon (float): Sinkhorn entropic regularisation. Defaults to
            0.003 (the paper/official default).
        sk_iters (int): Sinkhorn-Knopp iterations. Defaults to 100.
        seed (int): RNG seed (data shuffling, warm-up sampling). Defaults to 42.

    Attributes:
        fitted (bool): whether :meth:`fit` has been called.
        model (RepCONCModel): the model container (set after warm-up).
        pq (RepCONCPQ): the learnable PQ (set after warm-up).
    """

    def __init__(
        self,
        biencoder: BiEncoder,
        index: FlexIndex,
        M: int = 8,
        nbits: int = 8,
        device=None,
        sk_epsilon: float = 0.003,
        sk_iters: int = 100,
        seed: int = 42,
    ):
        self.biencoder = biencoder
        self.index = index
        self.d = index.payload()[2]['vec_size']
        if self.d % M != 0:
            raise ValueError(f"d={self.d} not divisible by M={M}")
        self.M = M
        if not (1 <= nbits <= 16):
            raise ValueError(f"nbits should be in range 1-16, got {nbits}")
        self.nbits = nbits
        self.Ks = 2 ** nbits
        self.device = infer_device(device)
        self.sk_epsilon = sk_epsilon
        self.sk_iters = sk_iters
        self.seed = seed

        self.fitted = False
        self.model: RepCONCModel | None = None
        self.pq: RepCONCPQ | None = None

        self._docnos: list[str] | None = None
        self._corpus_vecs: np.ndarray | None = None   # [N, d] (pre-training encoder)
        self._rotation_np: np.ndarray | None = None   # [d, d]
        self._codes: np.ndarray | None = None         # [N, M]
        self._docno2pos: dict[str, int] | None = None

        self._optimizer: torch.optim.Optimizer | None = None
        self._stage: str | None = None
        self._step: int = 0
        self._best_metric: float = float("-inf")

        # stage-1 mining / validation state (set by train_stage1)
        self._qrels_by_qid: dict[str, set[str]] | None = None   # qid -> positive docnos
        self._val_positions: np.ndarray | None = None           # small validation corpus (index positions)
        self._val_docnos: list[str] | None = None
        self._val_texts: list[str | None] | None = None
        logger.info(f"[RepCONCTrainer init] d={self.d} M={self.M} nbits={self.nbits} device={self.device}")

    # ------------------------------------------------------------------ warm-up

    def _warmup(self, sample_size: int = 10_000, warmup_file: str | None = None) -> None:
        """Learn the initial OPQ rotation and PQ centroids (faiss OPQ+PQ on a
        random corpus sample), initialise :attr:`model`, and compute the
        full-corpus argmin codes. Reuses the JPQ warm-up implementation.

        ``warmup_file`` (``.npz``) caches the warm-up state — the OPQ
        rotation, the PQ centroids and the full-corpus argmin codes — so a
        rerun of the same index/geometry skips the ~19 min OPQ+PQ training
        (copy the file into a fresh target dir to reuse across runs, the
        same convention as the hard-negative pool). It is loaded when
        present and consistent (identical metadata and corpus fingerprint);
        otherwise it is written after (re)training. A cache holding the
        rotation + centroids but no codes still skips the OPQ+PQ training —
        the codes are recomputed and the cache completed.
        """
        ensure_faiss_omp_compat()
        if self.model is not None:
            return
        docnos, vecs, _ = self.index.payload(return_docnos=True, return_dvecs=True)
        self._docnos = [str(x) for x in docnos.fwd]
        self._corpus_vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        N, d = self._corpus_vecs.shape
        if d != self.d:
            raise ValueError(f"index vectors have dim {d}, expected {self.d}")
        self._docno2pos = {docno: i for i, docno in enumerate(self._docnos)}

        sample_size = min(sample_size, N)
        rng = np.random.default_rng(self.seed)
        sample_ids = np.sort(rng.choice(N, size=sample_size, replace=False))
        # identity of the warm-up inputs (exact) + a probe of their content
        params = (f"M{self.M}_nbits{self.nbits}_d{d}_N{N}_"
                  f"seed{self.seed}_sample{sample_size}_v1")
        fingerprint = self._warmup_sample_fingerprint(sample_ids)

        rotation_np, centroids, codes = self._load_warmup_cache(
            warmup_file, params, fingerprint)
        # whether the steps below compute anything new (retraining, or
        # recomputing codes for a rotation+centroids-only cache)
        computed_new = rotation_np is None or codes is None
        if rotation_np is None:
            logger.info(f"[Warmup] training OPQ+PQ (M={self.M}, Ks={self.Ks}) on "
                        f"{sample_size} of {N} docs")
            pq_opq = ProductQuantizerFAISSIndexPQOPQ(self.M, Ks=self.Ks)
            with timer("Warmup / OPQ+PQ train"):
                pq_opq.fit(self._corpus_vecs[sample_ids])
            rotation_np = np.ascontiguousarray(pq_opq.opq, dtype=np.float32)
            centroids = np.ascontiguousarray(pq_opq.centroids, dtype=np.float32)
        if codes is None:
            with timer("Warmup / full-corpus argmin codes"):
                codes = _argmin_codes_np(self._corpus_vecs @ rotation_np, centroids)
        if warmup_file is not None and computed_new:
            self._save_warmup_cache(warmup_file, params, fingerprint,
                                    rotation_np, centroids, codes)

        self._rotation_np = rotation_np
        self.pq = RepCONCPQ(
            centroids=torch.from_numpy(centroids).to(self.device),
            rotation=torch.from_numpy(rotation_np).to(self.device),
            epsilon=self.sk_epsilon, iters=self.sk_iters, use_constraint=True)
        self.model = RepCONCModel(self.biencoder, self.pq).to(self.device)
        self._codes = codes
        logger.info(f"[Warmup] codes {self._codes.shape} {self._codes.dtype}")

    def _warmup_sample_fingerprint(self, sample_ids: np.ndarray,
                                   probe_rows: int = 10_000) -> str:
        """sha256 over a deterministic strided probe of the warm-up sample.

        The sample can be the whole corpus (~27 GB for the 8.8M-doc MS MARCO
        index), so hashing every row is impractical; up to ``probe_rows``
        evenly spaced rows pin the sampled content against any realistic
        corpus change, while the exact (M, nbits, d, N, seed, sample_size)
        metadata stored alongside pins the rest.
        """
        stride = max(1, len(sample_ids) // probe_rows)
        probe = self._corpus_vecs[sample_ids[::stride]]
        return hashlib.sha256(np.ascontiguousarray(probe).tobytes()).hexdigest()

    def _load_warmup_cache(self, warmup_file: str | None, params: str,
                           fingerprint: str) -> tuple[np.ndarray | None,
                                                      np.ndarray | None,
                                                      np.ndarray | None]:
        """Load ``(rotation, centroids, codes)`` from ``warmup_file`` when
        present, consistent (matching ``params`` and corpus ``fingerprint``)
        and readable. Returns ``(None, None, None)`` on any miss so the
        caller retrains; a file lacking ``codes`` still yields the rotation
        and centroids (the caller recomputes the codes)."""
        if warmup_file is None or not os.path.isfile(warmup_file):
            return None, None, None
        try:
            with np.load(warmup_file, allow_pickle=False) as z:
                if z["params"].tobytes().decode() != params or \
                        z["fingerprint"].tobytes().decode() != fingerprint:
                    logger.warning(f"[Warmup] warm-up cache {warmup_file} is inconsistent "
                                   f"(params or corpus fingerprint mismatch); retraining")
                    return None, None, None
                rotation = np.ascontiguousarray(z["rotation"], dtype=np.float32)
                centroids = np.ascontiguousarray(z["centroids"], dtype=np.float32)
                codes = z["codes"] if "codes" in z else None
                logger.info(f"[Warmup] reusing cached OPQ+PQ state from {warmup_file}"
                            + ("" if codes is not None else " (codes missing; recomputing)"))
                return rotation, centroids, codes
        except Exception as e:  # corrupt/foreign cache: retrain
            logger.warning(f"[Warmup] could not load warm-up cache {warmup_file} "
                           f"({e}); retraining")
            return None, None, None

    def _save_warmup_cache(self, warmup_file: str, params: str, fingerprint: str,
                           rotation: np.ndarray, centroids: np.ndarray,
                           codes: np.ndarray) -> None:
        d = os.path.dirname(warmup_file)
        if d:
            os.makedirs(d, exist_ok=True)
        np.savez(warmup_file, params=params.encode(), fingerprint=fingerprint.encode(),
                 rotation=np.ascontiguousarray(rotation, dtype=np.float32),
                 centroids=np.ascontiguousarray(centroids, dtype=np.float32),
                 codes=np.ascontiguousarray(codes))
        logger.info(f"[Warmup] saved OPQ+PQ state + codes to {warmup_file}")

    # --------------------------------------------------------------- stage 1

    def train_stage1(
        self,
        triples: Iterable[dict],
        *,
        batch_size: int = 32,
        epochs: int = 1,
        total_steps: int | None = None,
        lr_encoder: float = 5e-6,
        lr_centroid: float = 2e-4,
        lambda_mse: float | None = None,
        hardneg_topk: int | None = 11,
        temperature: float = 1.0,
        eval_queries: pd.DataFrame | None = None,
        eval_qrels: pd.DataFrame | None = None,
        valid_every: int = 100,
        patience: int = 5,
        metric: str = "nDCG@10",
        checkpoint_dir: str | None = None,
        resume: bool = False,
        encode_batch_size: int = 256,
        corpus_texts: dict[str, str] | None = None,
        hardneg_pool: int = 200,
        hardneg_per_query: int = 11,
        valid_topk: int = 100,
        hardneg_file: str | None = None,
        warmup_file: str | None = None,
        candidate_scope: str = "own",
        use_gradcache: bool = False,
        cache_chunk_size: int = 64,
    ) -> float:
        """Stage-1 training: encoder + centroids, ranking + clustering loss.

        Args:
            triples: stage-1 text triples, each
                ``{"qid"?: str, "query": str, "doc_id_a": <positive text>,
                "doc_id_b": <negative text> | [<negative text>, ...]}``;
                ``"pos_docno"`` / ``"neg_docnos"`` (document identifiers)
                may be included to enable hard-negative mining and
                false-negative masking.
            batch_size: queries per training step. All of a batch's documents
                (positives, explicit negatives, mined hard negatives) are
                quantised in a *single* Sinkhorn batch, and every positive of
                the batch is a candidate for every query (in-batch
                negatives). Defaults to 32; with in-batch negatives the
                effective candidate set grows with the batch, so the
                official 4096 (or at least 1024) matters.
            epochs: number of passes over ``triples`` (used unless
                ``total_steps`` is given). Defaults to 1.
            total_steps: explicit step budget (overrides ``epochs``).
            lr_encoder: learning rate for the biencoder parameters. Defaults
                to 5e-6 (paper §4.1; the official script uses 2e-5).
            lr_centroid: learning rate for the PQ centroids. Defaults to
                2e-4 (paper; the official script uses 5e-4).
            lambda_mse: clustering-loss weight (paper Eq. 8). Defaults to
                :func:`pyterrier_dr.repconc.losses.paper_lambda` for ``M``;
                the official script uses 1e-4 (and so does the CLI).
            hardneg_topk: if set, only the ``hardneg_topk`` most similar
                mined hard negatives per query remain active (the official
                ``dynamic_topk_hard_negative``; the official value is 11).
            temperature: similarity temperature (the official default is 1).
            eval_queries / eval_qrels: validation data (``qid``/``query`` and
                ``qid``/``docno``/``label``). Qrels are filtered to the
                index's documents. If omitted, validation and early stopping
                are disabled.
            valid_every: run validation every this many steps (ignored
                without eval data, in which case a periodic checkpoint is
                written). Defaults to 100.
            patience: validations without improvement before early stopping.
                Defaults to 5.
            metric: validation metric for early stopping. Defaults to
                ``nDCG@10`` (RR@10, Recall@1000 and nDCG@10 are all computed).
            checkpoint_dir: where to write ``best.pt``/``last.pt``. If None,
                a temporary directory is used (deleted at exit).
            resume: resume from ``last.pt`` in ``checkpoint_dir`` if present.
            encode_batch_size: batch size for the biencoder's text encoding.
            corpus_texts: ``docno -> text`` map for the index documents.
                When provided together with items that carry docnos, mined
                hard negatives are resolved to texts; when provided together
                with eval data, stage-1 validation runs on a small
                re-encoded candidate corpus (see the module docstring).
            hardneg_pool: top-k retrieval depth per query when mining hard
                negatives from the warm-up index (official: 200).
            hardneg_per_query: number of hard negatives sampled per query
                (official: 11; ``0`` disables mining).
            valid_topk: warm-up retrieval depth per validation query when
                building the small validation corpus
                (official ``4_gen_valid_set.sh``: 100).
            hardneg_file: where to cache the mined hard-negative pools
                (``.npz``); loaded if present and consistent, written
                otherwise. If None, no caching.
            warmup_file: where to cache the OPQ+PQ warm-up state (``.npz``;
                rotation, centroids and full-corpus codes) for reuse across
                runs — see :meth:`_warmup`. Only used if the warm-up has not
                already been performed (e.g. via :meth:`fit`).
            candidate_scope: which documents of the batch are candidates in
                each query's ranking loss. ``"own"`` (default): the in-batch
                positives, the row's own explicit negatives and its mined
                hard negatives. ``"batch"``: *every* document of the batch is
                a candidate for every query, with no dynamic reduction
                (ablation). ``"official"``: the official objective — the
                candidate *population* is every document of the batch,
                false-negative and duplicate documents are masked, and the
                dynamic top-k keeps only the ``hardneg_topk`` hardest
                candidates of the *whole* population per query (in-batch
                positives of other rows can be selected as negatives).
            use_gradcache: if True, run the step in GradCache mode (the
                official's memory scheme): the ranking batch is decoupled
                from the encoder forward batch, so much larger batches fit
                (see :meth:`_stage1_step_gradcache`). The clustering loss is
                then the official's *per-chunk* mean, so the effective MSE
                weight is ``lambda_mse * Ntot / cache_chunk_size``.
            cache_chunk_size: queries (and documents) per encoder chunk in
                GradCache mode (the official ``cache_chunk_size``; its
                script uses 64). Ignored unless ``use_gradcache``.

        Returns:
            The best validation metric achieved (``-inf`` if no eval data).
        """
        if self.model is None:
            self._warmup(warmup_file=warmup_file)
        if lambda_mse is None:
            lambda_mse = paper_lambda(self.M)
        if candidate_scope not in ("own", "batch", "official"):
            raise ValueError(f"candidate_scope must be 'own', 'batch' or 'official', "
                             f"got {candidate_scope!r}")
        if use_gradcache and cache_chunk_size < 1:
            raise ValueError(f"cache_chunk_size must be >= 1, got {cache_chunk_size}")
        items = normalize_stage1(triples)
        if not items:
            raise ValueError("stage 1 training data is empty")

        self._qrels_by_qid = _build_qrels_by_qid(items)
        self._setup_hardnegs(items, corpus_texts, hardneg_pool, hardneg_per_query,
                             hardneg_file, encode_batch_size)

        optimizer = torch.optim.AdamW([
            {"params": self.model.encoder_parameters(), "lr": lr_encoder},
            {"params": [self.pq.centroids], "lr": lr_centroid},
        ], weight_decay=0.0)
        self.model.set_train(True)
        self._set_gradient_checkpointing(True)
        self._optimizer = optimizer
        self._stage = "stage1"

        if checkpoint_dir is None:
            checkpoint_dir = tempfile.mkdtemp("repconc_checkpoints")
            atexit.register(shutil.rmtree, checkpoint_dir, ignore_errors=True)
        best_metric = float("-inf")
        valids_since_improve = 0
        best_step = 0
        if resume:
            last_path = os.path.join(checkpoint_dir, "last.pt")
            if os.path.isfile(last_path):
                st, bm = _load_checkpoint(last_path, model=self.model, optimizer=optimizer, trainer_self=self)
                best_metric, self._step = bm, st
                logger.info(f"[CKPT] Resumed from {last_path}: step={st}, best={best_metric:.6f}")

        self._val_positions = None  # stage 1 owns the small validation corpus
        eval_queries, eval_qrels = prepare_validation_data(eval_queries, eval_qrels, self._docnos)
        if eval_queries is None or eval_qrels is None:
            logger.warning("[RepCONC][stage1] no eval data: validation and early stopping disabled")
        elif corpus_texts is not None:
            self._prepare_validation_corpus(eval_queries, eval_qrels, valid_topk, corpus_texts, encode_batch_size)
        else:
            logger.warning("[RepCONC][stage1] no corpus_texts: validating with the (stale) "
                           "warm-up vectors/codes; pass corpus_texts for the official "
                           "small re-encoded validation corpus")

        loader = get_dataloader(items, batch_size, shuffle=True, seed=self.seed)
        n_steps = total_steps if total_steps is not None else epochs * max(1, math.ceil(len(items) / batch_size))
        n_hn = sum(len(it.get("hardneg_docnos", [])) for it in items)
        logger.info(f"[RepCONC][stage1] {len(items)} triples, batch={batch_size}, steps={n_steps}, "
                    f"lambda_mse={lambda_mse}, hardneg_topk={hardneg_topk}, "
                    f"candidate_scope={candidate_scope}, "
                    f"{'gradcache chunk=' + str(cache_chunk_size) if use_gradcache else 'single-graph'}, "
                    f"hardnegs={n_hn} ({n_hn / len(items):.2f}/item)")

        if use_gradcache:
            _step_fn = (lambda batch: self._stage1_step_gradcache(
                batch, optimizer, temperature, lambda_mse, hardneg_topk,
                candidate_scope, cache_chunk_size))
        else:
            _step_fn = (lambda batch: self._stage1_step(batch, optimizer, temperature, lambda_mse,
                                                        hardneg_topk, encode_batch_size,
                                                        candidate_scope))
        try:
            best_metric = self._train_loop(
                n_steps, loader, optimizer,
                _step_fn,
                tag="stage1", eval_queries=eval_queries, eval_qrels=eval_qrels,
                valid_every=valid_every, patience=patience, metric=metric,
                checkpoint_dir=checkpoint_dir, best_metric=best_metric,
                valids_since_improve=valids_since_improve, best_step=best_step)
        finally:
            self._set_gradient_checkpointing(False)
        return best_metric

    def _stage1_step(self, batch: list[dict], optimizer: torch.optim.Optimizer,
                     temperature: float, lambda_mse: float,
                     hardneg_topk: int | None, encode_batch_size: int,
                     candidate_scope: str = "own") -> float:
        """One stage-1 step: in-batch + explicit + mined-hard-negative
        cross-entropy on quantised documents (straight-through, paper Eqs.
        9-10) plus the (weighted) clustering loss.

        Candidate layout, per row ``b`` (contiguous flat documents):
        ``[pos_b, rand_b..., hard_b...]``. The final candidate mask is
        :meth:`_stage1_candidate_mask`, which depends on ``candidate_scope``:
        ``"own"`` — in-batch positives plus the row's own negatives, with the
        top-k reduction over the row's own mined-hard block; ``"batch"`` —
        every document of the batch is a candidate (no dynamic reduction);
        ``"official"`` — the official objective (full population,
        false-negative + duplicate masking, full-population dynamic top-k).
        In all scopes, the row's own positive is always kept active.
        """
        B = len(batch)
        queries = [it["query"] for it in batch]

        doc_texts: list[str] = []
        starts: list[int] = []
        pos_docnos: list[str | None] = []
        rand_docnos: list[list[str | None]] = []
        hard_docnos: list[list[str]] = []
        hard_cols: list[list[int]] = []
        for it in batch:
            starts.append(len(doc_texts))
            doc_texts.append(it["pos"])
            pos_docnos.append(it.get("pos_docno"))
            nds = it.get("neg_docnos") or []
            for neg in it["negs"]:
                doc_texts.append(neg)
            rdn = [nds[j] if j < len(nds) else None for j in range(len(it["negs"]))]
            rand_docnos.append(rdn)
            hdn = list(it.get("hardneg_docnos", []))
            s, nrand = starts[-1], len(it["negs"])
            hard_cols.append(list(range(s + 1 + nrand, s + 1 + nrand + len(hdn))))
            for hn_text in it.get("hardneg_texts", []):
                doc_texts.append(hn_text)
            hard_docnos.append(hdn)
        Ntot = len(doc_texts)
        # flat docno per candidate document, in layout order (for the
        # duplicate mask): [pos_b, rand_b..., hard_b...] per row
        docnos_flat: list[str | None] = []
        for b in range(B):
            docnos_flat.append(pos_docnos[b])
            docnos_flat.extend(rand_docnos[b])
            docnos_flat.extend(hard_docnos[b])

        # document assignments: ALL documents of the batch in a single
        # Sinkhorn batch (the official convention), so the per-subspace
        # uniform-utilisation constraint holds across the whole ranking set
        # (encode_* return embeddings in the *rotated* space)
        q = self.model.encode_queries(queries, batch_size=encode_batch_size).to(self.device)     # [B, d]
        d = self.model.encode_docs(doc_texts, batch_size=encode_batch_size).to(self.device)       # [Ntot, d]
        codes = self.pq.quantize(d)                                                               # [Ntot, M] (no grad, constrained)
        d_hat = self.pq.decode(codes)                                                             # [Ntot, d], grad via centroids
        d_st = straight_through(d, d_hat)                                                         # fwd: d_hat; bwd: d AND d_hat

        sims = (d_st @ q.T) / temperature                                                          # [Ntot, B]
        labels = torch.tensor(starts, dtype=torch.long, device=self.device)  # row b's positive
        self._check_stage1_layout(doc_texts, batch, starts, Ntot)
        mask = self._stage1_candidate_mask(batch, starts, pos_docnos, rand_docnos, hard_docnos,
                                           hard_cols, docnos_flat, sims,
                                           candidate_scope, hardneg_topk)
        # row b's positive sits at (labels[b], b) in the [Ntot, B] mask
        if not bool(mask[labels, torch.arange(B, device=self.device)].all()):
            raise RuntimeError("stage-1 candidate mask deactivates a row's own positive; "
                               "check qid/docno alignment in the training data")
        logits = sims.T.masked_fill(~mask.T, -10000.0)                                            # [B, Ntot]
        loss_r = F.cross_entropy(logits, labels)
        loss_m = clustering_loss(d_hat, d)
        loss = loss_r + lambda_mse * loss_m

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return loss.item()

    @staticmethod
    def _check_stage1_layout(doc_texts: list[str], batch: list[dict],
                             starts: list[int], Ntot: int) -> None:
        """Invariants of the candidate layout (cheap, per step):

        * every label (``starts[b]``) is a valid candidate position;
        * the label of row ``b`` points at row ``b``'s *positive* document
          (``doc_texts[starts[b]] is batch[b]["pos"]``) — a layout/label
          mismatch would silently train against the wrong positives.
        """
        if not starts or min(starts) < 0 or max(starts) >= Ntot:
            raise RuntimeError("stage-1 labels out of range: candidate "
                               f"layout/labels mismatch (starts={starts[:5]}..., Ntot={Ntot})")
        for b, (s, it) in enumerate(zip(starts, batch)):
            if doc_texts[s] is not it["pos"]:
                raise RuntimeError(f"stage-1 candidate layout/labels mismatch: "
                                   f"label of row {b} does not point at its positive")

    def _stage1_step_gradcache(self, batch: list[dict], optimizer: torch.optim.Optimizer,
                               temperature: float, lambda_mse: float,
                               hardneg_topk: int | None, candidate_scope: str,
                               cache_chunk_size: int) -> float:
        """One stage-1 step in GradCache mode (the official's memory scheme:
        the ranking batch is decoupled from the encoder forward batch, so
        the batch can be much larger than what fits with a single autograd
        graph).

        * **Phase A** — encode all queries and documents *without*
          gradients, in ``cache_chunk_size`` chunks; cache the embeddings
          and save the RNG state of each chunk (so the dropout masks are
          identical in phase C).
        * **Phase B** — quantise all documents in a single Sinkhorn batch
          (no grad) and compute the ranking loss in embedding space on the
          cached leaves (same masks/top-k as the single-graph step),
          yielding the embedding gradients.
        * **Phase C** — re-forward each chunk *with* gradients and step it
          with its cached embedding gradient (surrogate dot). For
          documents the cached gradient is applied to BOTH the continuous
          embedding (encoder, straight-through) and the re-decoded
          quantised embedding (centroids), plus the *per-chunk* clustering
          loss — the official's convention, which makes the effective MSE
          weight ``lambda * Ntot / chunk`` (its chunk is 64 docs, so the
          script's 1e-4 weighs in at ~0.05-0.08 for batch 4096).

        Peak activation memory is one chunk, independent of the batch.
        """
        B = len(batch)
        C = max(1, int(cache_chunk_size))
        queries = [it["query"] for it in batch]

        # --- layout (identical to the single-graph step)
        doc_texts: list[str] = []
        starts: list[int] = []
        pos_docnos: list[str | None] = []
        rand_docnos: list[list[str | None]] = []
        hard_docnos: list[list[str]] = []
        hard_cols: list[list[int]] = []
        for it in batch:
            starts.append(len(doc_texts))
            doc_texts.append(it["pos"])
            pos_docnos.append(it.get("pos_docno"))
            nds = it.get("neg_docnos") or []
            for neg in it["negs"]:
                doc_texts.append(neg)
            rand_docnos.append([nds[j] if j < len(nds) else None for j in range(len(it["negs"]))])
            hdn = list(it.get("hardneg_docnos", []))
            s, nrand = starts[-1], len(it["negs"])
            hard_cols.append(list(range(s + 1 + nrand, s + 1 + nrand + len(hdn))))
            for hn_text in it.get("hardneg_texts", []):
                doc_texts.append(hn_text)
            hard_docnos.append(hdn)
        Ntot = len(doc_texts)
        docnos_flat: list[str | None] = []
        for b in range(B):
            docnos_flat.append(pos_docnos[b])
            docnos_flat.extend(rand_docnos[b])
            docnos_flat.extend(hard_docnos[b])
        self._check_stage1_layout(doc_texts, batch, starts, Ntot)

        # --- phase A: no-grad chunked encoding, per-chunk RNG states
        q_parts, q_states = [], []
        d_parts, d_states = [], []
        with torch.no_grad():
            for i in range(0, B, C):
                q_states.append(_get_rng_state_all())
                q_parts.append(self.model.encode_queries(queries[i:i + C],
                                                         batch_size=len(queries[i:i + C])))
            for i in range(0, Ntot, C):
                d_states.append(_get_rng_state_all())
                d_parts.append(self.model.encode_docs(doc_texts[i:i + C],
                                                      batch_size=len(doc_texts[i:i + C])))
        q = torch.cat(q_parts, dim=0).detach()      # [B, d]
        d = torch.cat(d_parts, dim=0).detach()      # [Ntot, d]

        # --- phase B: quantise + ranking loss in embedding space
        codes = self.pq.quantize(d)                              # [Ntot, M] (no grad)
        d_hat = self.pq.decode(codes).detach().clone().requires_grad_(True)
        q_leaf = q.clone().requires_grad_(True)
        sims = (d_hat @ q_leaf.T) / temperature                  # [Ntot, B]
        labels = torch.tensor(starts, dtype=torch.long, device=self.device)
        mask = self._stage1_candidate_mask(batch, starts, pos_docnos, rand_docnos, hard_docnos,
                                           hard_cols, docnos_flat, sims,
                                           candidate_scope, hardneg_topk)
        # row b's positive sits at (labels[b], b) in the [Ntot, B] mask
        if not bool(mask[labels, torch.arange(B, device=self.device)].all()):
            raise RuntimeError("stage-1 (gradcache) candidate mask deactivates a row's "
                               "own positive; check qid/docno alignment in the training data")
        logits = sims.T.masked_fill(~mask.T, -10000.0)
        co_loss = F.cross_entropy(logits, labels)
        co_loss.backward()
        g_q = q_leaf.grad
        g_dhat = d_hat.grad
        with torch.no_grad():
            # full-batch clustering loss on the cached values (no grad) so
            # the logged number is comparable to the single-graph step
            mse_full = clustering_loss(d_hat, d).item()

        # --- phase C: chunked encoder backward + centroid backward
        optimizer.zero_grad(set_to_none=True)
        for i, st in enumerate(q_states):
            _set_rng_state_all(st)
            sl = slice(i * C, (i + 1) * C)
            q_c = self.model.encode_queries(queries[sl], batch_size=len(queries[sl]))
            (q_c * g_q[sl]).sum().backward()
        for i, st in enumerate(d_states):
            _set_rng_state_all(st)
            sl = slice(i * C, (i + 1) * C)
            d_c = self.model.encode_docs(doc_texts[sl], batch_size=len(doc_texts[sl]))
            d_hat_c = self.pq.decode(codes[sl])
            surrogate = ((d_c * g_dhat[sl]).sum() + (d_hat_c * g_dhat[sl]).sum()
                         + lambda_mse * clustering_loss(d_hat_c, d_c))
            surrogate.backward()
        optimizer.step()
        return co_loss.item() + lambda_mse * mse_full

    def _stage1_static_mask(self, batch: list[dict], starts: list[int],
                            pos_docnos: list[str | None],
                            rand_docnos: list[list[str | None]],
                            hard_docnos: list[list[str]],
                            qrels_by_qid: dict[str, set[str]] | None,
                            scope: str = "own") -> torch.Tensor:
        """Static candidate mask (doc x query), before the dynamic hard-neg
        top-k. ``scope="own"``: active for query ``b`` are the in-batch
        positives (in-batch negatives) plus row ``b``'s own explicit random
        and mined hard negatives. ``scope="batch"``: every document of the
        batch is a candidate for every query (ablation: the official
        candidate *population* with no dynamic reduction). ``scope="official"``
        uses the same population (the official candidate set); the duplicate
        masking and the dynamic top-k reduction that complete the official
        objective are applied on top by :meth:`_stage1_candidate_mask`.

        In all scopes, candidate documents that are positives of query
        ``b`` (the training qrels ``qid -> positive docnos``) are masked out
        (false-negative masking); the row's own positive (the label) is
        always kept."""
        B = len(batch)
        Ntot = sum(1 + len(it["negs"]) + len(it.get("hardneg_docnos", [])) for it in batch)
        if scope in ("batch", "official"):
            mask = torch.ones((Ntot, B), dtype=torch.bool, device=self.device)
        else:
            mask = torch.zeros((Ntot, B), dtype=torch.bool, device=self.device)
            starts_t = torch.tensor(starts, dtype=torch.long, device=self.device)
            # in-batch positives are candidates for all queries
            mask[starts_t, :] = True
            for b, it in enumerate(batch):
                s = starts[b]
                n_extra = len(it["negs"]) + len(it.get("hardneg_docnos", []))
                if n_extra:
                    mask[s + 1: s + 1 + n_extra, b] = True
        if qrels_by_qid:
            # map every in-batch document position to its docno, so any
            # candidate (in-batch, own or other row) that is a positive of
            # query b is masked
            docno_positions: dict[str, list[int]] = {}
            for b, it in enumerate(batch):
                s = starts[b]
                if pos_docnos[b] is not None:
                    docno_positions.setdefault(pos_docnos[b], []).append(s)
                for j, dn in enumerate(rand_docnos[b]):
                    if dn is not None:
                        docno_positions.setdefault(dn, []).append(s + 1 + j)
                off = s + 1 + len(it["negs"])
                for j, dn in enumerate(hard_docnos[b]):
                    docno_positions.setdefault(dn, []).append(off + j)
            for b, it in enumerate(batch):
                qset = qrels_by_qid.get(it.get("qid"))
                if not qset:
                    continue
                for p in qset:
                    for pos in docno_positions.get(p, ()):
                        if pos != starts[b]:   # keep the row's own positive
                            mask[pos, b] = False
        return mask

    @staticmethod
    def _duplicate_mask(docnos_flat: list[str | None], starts: list[int],
                        B: int, device: torch.device) -> torch.Tensor:
        """``[Ntot, B]`` duplicate mask (the official
        ``_compute_mask_for_duplicate_negative``): when a docno occurs
        several times in the batch, every occurrence *after the first* is
        masked (for all queries), so a document never counts twice in the
        candidate set. A row's own positive (its label position) is never
        masked."""
        Ntot = len(docnos_flat)
        dup = torch.zeros((Ntot, B), dtype=torch.bool, device=device)
        pos_positions = set(starts)
        seen: set[str] = set()
        for pos, dn in enumerate(docnos_flat):
            if dn is None:
                continue
            if pos in pos_positions:
                seen.add(dn)          # the label keeps the docno "seen"
                continue
            if dn in seen:
                dup[pos, :] = True
            else:
                seen.add(dn)
        return dup

    def _stage1_candidate_mask(self, batch: list[dict], starts: list[int],
                               pos_docnos: list[str | None],
                               rand_docnos: list[list[str | None]],
                               hard_docnos: list[list[str]],
                               hard_cols: list[list[int]],
                               docnos_flat: list[str | None],
                               sims: torch.Tensor,
                               candidate_scope: str,
                               hardneg_topk: int | None) -> torch.Tensor:
        """The final (doc x query) candidate mask for stage 1, shared by the
        single-graph and GradCache steps.

        ``scope="official"`` implements the official objective: the
        candidate *population* is every document of the batch, false-
        negative and duplicate documents are masked out, and the dynamic
        top-k keeps, for each query, its positive plus the
        ``hardneg_topk`` hardest candidates of the *whole* population
        (in-batch positives of other rows are fair game as negatives).
        ``scope="own"`` / ``"batch"`` keep the pre-official behaviours
        (top-k over the row's own mined-hard block only).
        """
        mask = self._stage1_static_mask(batch, starts, pos_docnos, rand_docnos,
                                        hard_docnos, self._qrels_by_qid,
                                        scope=candidate_scope)
        if candidate_scope == "official":
            mask = mask & ~self._duplicate_mask(docnos_flat, starts, len(batch),
                                                self.device)
        if candidate_scope == "official":
            labels = torch.tensor(starts, dtype=torch.long, device=self.device)
            mask = _stage1_dynamic_topk_mask(sims, mask, labels, hardneg_topk)
        else:
            mask = _hardneg_topk_mask(sims, mask, hard_cols, hardneg_topk)
        return mask

    # --------------------------------------------------- stage-1 hard negatives

    def _setup_hardnegs(self, items: list[dict], corpus_texts: dict[str, str] | None,
                        hardneg_pool: int, hardneg_per_query: int,
                        hardneg_file: str | None, encode_batch_size: int) -> None:
        """Attach mined hard negatives (``hardneg_docnos``/``hardneg_texts``,
        aligned) to every stage-1 item.

        Mining (the official ``run_extract_hardneg`` convention): top-
        ``hardneg_pool`` retrieval per *unique* query from the warm-up PQ
        index, minus the query's training positives — the pool is stored in
        full and up to ``hardneg_per_query`` documents are then sampled
        *per training row* (a row-seeded RNG; the official resamples per
        row too). Items without a ``qid``/``pos_docno`` get empty lists
        (in-batch negatives still apply). The pools are cached in
        ``hardneg_file`` (``.npz``) and reused when present and consistent.
        """
        K = int(hardneg_per_query)
        if K <= 0:
            for it in items:
                it["hardneg_docnos"] = []
                it["hardneg_texts"] = []
            logger.info("[RepCONC][stage1] hard-negative mining disabled (hardneg_per_query=0)")
            return
        if self._qrels_by_qid is None:
            logger.warning("[RepCONC][stage1] items carry no docnos: hard-negative mining "
                           "and false-negative masking disabled")
            for it in items:
                it["hardneg_docnos"] = []
                it["hardneg_texts"] = []
            return
        if corpus_texts is None:
            # without a docno->text map the mined documents cannot be encoded,
            # so mining would be wasted: skip it (false-negative masking still
            # applies, since it only needs the docnos)
            logger.warning("[RepCONC][stage1] no corpus_texts: hard-negative mining "
                           "skipped (in-batch negatives and masking still apply)")
            for it in items:
                it["hardneg_docnos"] = []
                it["hardneg_texts"] = []
            return

        qids: list[str] = []
        qid_row: dict[str, int] = {}
        qtext: dict[str, str] = {}
        for it in items:
            qid = it.get("qid")
            if qid is not None and qid not in qid_row:
                qid_row[qid] = len(qids)
                qids.append(qid)
                qtext[qid] = it["query"]
        if not qids:
            logger.warning("[RepCONC][stage1] items carry no qids: hard-negative mining disabled")
            for it in items:
                it["hardneg_docnos"] = []
                it["hardneg_texts"] = []
            return

        # v2: the cache holds the full mined pool per query (per-row K
        # sampling happens below), unlike the v1 single shared sample
        params = f"M{self.M}_nbits{self.nbits}_pool{hardneg_pool}_k{K}_seed{self.seed}_v2"
        mined = None
        if hardneg_file is not None and os.path.isfile(hardneg_file):
            try:
                with np.load(hardneg_file, allow_pickle=False) as z:
                    if z["params"].tobytes().decode() == params and z["qids"].tolist() == qids:
                        mined = z["docnos"]
                        logger.info(f"[RepCONC][stage1] loaded hard-negative pools for {len(qids)} "
                                    f"queries from {hardneg_file}")
            except Exception as e:  # corrupt/foreign cache: re-mine
                logger.warning(f"[RepCONC][stage1] could not load hard-negative cache "
                               f"{hardneg_file} ({e}); re-mining")
        if mined is None:
            mined = self._mine_hard_negatives(qids, qtext, hardneg_pool, K, encode_batch_size)
            if hardneg_file is not None:
                d = os.path.dirname(hardneg_file)
                if d:
                    os.makedirs(d, exist_ok=True)
                np.savez(hardneg_file, params=params.encode(),
                         qids=np.array(qids), docnos=np.ascontiguousarray(mined))
                logger.info(f"[RepCONC][stage1] saved hard-negative pools to {hardneg_file}")

        # per-row sampling of up to K documents from the query's mined pool
        # (the official resamples per training row); a row-seeded RNG keeps
        # it deterministic for a given seed and item order
        missing_texts = 0
        for i, it in enumerate(items):
            qid = it.get("qid")
            docnos: list[str] = []
            texts: list[str] = []
            if qid is not None and qid in qid_row:
                avail = [int(p) for p in mined[qid_row[qid]] if p >= 0]
                if avail:
                    if len(avail) <= K:
                        take = avail
                    else:
                        rng = np.random.default_rng(self.seed * 1_000_003 + i)
                        take = [int(x) for x in rng.choice(avail, size=K, replace=False)]
                    for p in take:
                        dn = self._docnos[p]
                        txt = corpus_texts.get(dn) if corpus_texts is not None else None
                        if txt is None:
                            missing_texts += 1
                            continue
                        docnos.append(dn)
                        texts.append(txt)
            it["hardneg_docnos"] = docnos
            it["hardneg_texts"] = texts
        if missing_texts:
            logger.warning(f"[RepCONC][stage1] {missing_texts} mined hard negatives had no "
                           "corpus text and were dropped")
        n_hn = sum(len(it["hardneg_docnos"]) for it in items)
        logger.info(f"[RepCONC][stage1] mined hard negatives: {n_hn} for {len(items)} items "
                    f"({n_hn / len(items):.2f}/item; pool={hardneg_pool}, k={K})")

    def _mine_hard_negatives(self, qids: list[str], qtext: dict[str, str],
                             pool: int, K: int, encode_batch_size: int) -> np.ndarray:
        """Top-``pool`` retrieval per query from the warm-up PQ index (current
        codes + centroids), minus the query's training positives — the
        official ``run_extract_hardneg`` pool (its ``hardneg.json``). Returns
        ``[len(qids), min(pool, N)]`` int64 *index positions* in retrieval
        order, ``-1``-padded. The per-row sampling of up to ``K`` documents
        happens in :meth:`_setup_hardnegs` (the official resamples per
        training row, so the pool is stored in full)."""
        ensure_faiss_omp_compat()
        N = len(self._docnos)
        index = faiss.IndexPQ(self.d, self.M, self.nbits, faiss.METRIC_INNER_PRODUCT)
        index.is_trained = True
        faiss.copy_array_to_vector(self.pq.centroids.detach().cpu().numpy().reshape(-1),
                                   index.pq.centroids)
        codes = np.ascontiguousarray(self._codes)
        packed = codes.reshape(-1) if self.nbits == 8 else pack_pq_codes(codes, self.nbits)
        faiss.copy_array_to_vector(packed, index.codes)
        index.ntotal = N

        self.model.set_train(False)
        depth = min(int(pool), N)
        out = np.full((len(qids), depth), -1, dtype=np.int64)
        try:
            with timer("Stage1 / hard-negative mining"):
                for start in pt.tqdm(range(0, len(qids), encode_batch_size),
                                     desc="[RepCONC] mining hard negatives", unit="chunk"):
                    chunk = qids[start:start + encode_batch_size]
                    # no grad here
                    q = self.model.encode_queries([qtext[qid] for qid in chunk],
                                                  batch_size=encode_batch_size)
                    _, I = index.search(q.detach().cpu().numpy().astype(np.float32), depth)
                    for i, qid in enumerate(chunk):
                        cand = I[i].astype(np.int64)
                        cand = cand[cand >= 0]
                        qrels_pos = [self._docno2pos[dn] for dn in self._qrels_by_qid.get(qid, ())
                                     if dn in self._docno2pos]
                        if qrels_pos:
                            cand = cand[~np.isin(cand, sorted(set(qrels_pos)))]
                        out[start + i, :cand.size] = cand
        finally:
            self.model.set_train(True)
        return out

    # ------------------------------------------------- stage-1 validation corpus

    def _prepare_validation_corpus(self, eval_queries: pd.DataFrame, eval_qrels: pd.DataFrame,
            valid_topk: int, corpus_texts: dict[str, str], encode_batch_size: int =256 )-> None:
        """Build the small stage-1 validation corpus: the union of the
        top-``valid_topk`` warm-up retrievals for the validation queries (the
        official ``4_gen_valid_set.sh`` convention). It is re-encoded with the
        *current* encoder and re-assigned to the *current* centroids at every
        validation (see :meth:`_validation_step`)."""
        ensure_faiss_omp_compat()
        N = len(self._docnos)
        index = faiss.IndexPQ(self.d, self.M, self.nbits, faiss.METRIC_INNER_PRODUCT)
        index.is_trained = True
        faiss.copy_array_to_vector(self.pq.centroids.detach().cpu().numpy().reshape(-1),
                                   index.pq.centroids)
        codes = np.ascontiguousarray(self._codes)
        packed = codes.reshape(-1) if self.nbits == 8 else pack_pq_codes(codes, self.nbits)
        faiss.copy_array_to_vector(packed, index.codes)
        index.ntotal = N

        self.model.set_train(False)
        try:
            # no grad here
            q = self.model.encode_queries(eval_queries["query"].astype(str).tolist(),
                                          batch_size=encode_batch_size)
            _, I = index.search(q.detach().cpu().numpy().astype(np.float32), min(valid_topk, N))
        finally:
            self.model.set_train(True)
        positions = np.unique(I[I >= 0].astype(np.int64))
        self._val_positions = positions
        self._val_docnos = [self._docnos[int(p)] for p in positions]
        self._val_texts = [corpus_texts.get(dn) for dn in self._val_docnos]
        missing = sum(1 for t in self._val_texts if t is None)
        logger.info(f"[RepCONC][val] small validation corpus: {len(positions)} docs "
                    f"(top-{valid_topk} warm-up retrieval over {len(eval_queries)} queries"
                    + (f"; {missing} without text (fall back to pre-training vectors)"
                       if missing else "") + ")")

    # --------------------------------------------------------------- stage 2

    def train_stage2(
        self,
        pairs: Iterable[dict],
        *,
        batch_size: int = 32,
        epochs: int = 1,
        total_steps: int | None = None,
        lr_query: float = 2e-6,
        lr_centroid: float = 2e-5,
        temperature: float = 1.0,
        dynamic_negs: int = 200,
        eval_queries: pd.DataFrame | None = None,
        eval_qrels: pd.DataFrame | None = None,
        valid_every: int = 100,
        patience: int = 5,
        metric: str = "nDCG@10",
        checkpoint_dir: str | None = None,
        resume: bool = False,
        encode_batch_size: int = 256,
        warmup_file: str | None = None,
    ) -> float:
        """Stage-2 training: fixed codes, dynamic negatives, ranking loss only.

        At the start of the stage the corpus codes are recomputed as the
        unconstrained argmin assignments of the (stage-1) centroids and held
        fixed for the rest of the stage. Negatives are the top-``dynamic_negs``
        documents (excluding the positive) retrieved from an in-memory PQ
        index whose centroids are re-synced with the current (training)
        centroids at every step. The document encoder is frozen by
        construction: stage-2 document vectors are never re-encoded, so it
        has no gradient path.

        Args:
            pairs: stage-2 pairs, each
                ``{"qid"?: str, "query": str, "doc_id_a": <positive docno>}``.
            batch_size: queries per training step. Defaults to 32.
            epochs / total_steps: as in :meth:`train_stage1`.
            lr_query: learning rate for the biencoder parameters. Defaults to
                2e-6 (official script; the paper reports marginal gains).
            lr_centroid: learning rate for the PQ centroids. Defaults to 2e-5.
            temperature: similarity temperature.
            dynamic_negs: dynamic negatives per query. Defaults to 200 (the
                official finetune script's value).
            eval_queries / eval_qrels / valid_every / patience / metric /
            checkpoint_dir / resume / encode_batch_size / warmup_file: as in
            :meth:`train_stage1`.

        Returns:
            The best validation metric achieved (``-inf`` if no eval data).
        """
        if self.model is None:
            self._warmup(warmup_file=warmup_file)
        items = normalize_stage2(pairs)
        if not items:
            raise ValueError("stage 2 training data is empty")
        unknown = [it["docno"] for it in items if it["docno"] not in self._docno2pos]
        if unknown:
            raise ValueError(f"stage 2 pairs reference {len(unknown)} docnos not in the index, e.g. {unknown[:3]}")
        N = len(self._docnos)
        dynamic_negs = max(0, min(dynamic_negs, N - 1))
        if dynamic_negs == 0:
            logger.warning("[RepCONC][stage2] dynamic_negs=0: no negatives, ranking loss is uninformative")

        # Stage 2 fixes the document codes for the whole stage (and never
        # re-encodes documents), so the stage-1 small re-encoded validation
        # corpus does not apply: validate over the full corpus with the
        # stage-fixed codes and the current centroids, as below.
        self._val_positions = None
        self._val_docnos = None
        self._val_texts = None

        # fix the codes for this stage (argmin under the current centroids)
        with timer("Stage2 / recompute fixed codes"):
            self._recompute_codes()

        optimizer = torch.optim.AdamW([
            {"params": self.model.encoder_parameters(), "lr": lr_query},
            {"params": [self.pq.centroids], "lr": lr_centroid},
        ], weight_decay=0.0)
        self.model.set_train(True)
        self._set_gradient_checkpointing(True)
        self._optimizer = optimizer
        self._stage = "stage2"

        neg_index = self._build_dynamic_neg_index()

        if checkpoint_dir is None:
            checkpoint_dir = tempfile.mkdtemp("repconc_checkpoints")
            atexit.register(shutil.rmtree, checkpoint_dir, ignore_errors=True)
        best_metric = float("-inf")
        valids_since_improve = 0
        best_step = 0
        if resume:
            last_path = os.path.join(checkpoint_dir, "last.pt")
            if os.path.isfile(last_path):
                st, bm = _load_checkpoint(last_path, model=self.model, optimizer=optimizer, trainer_self=self)
                best_metric, self._step = bm, st
                logger.info(f"[CKPT] Resumed from {last_path}: step={st}, best={best_metric:.6f}")

        eval_queries, eval_qrels = prepare_validation_data(eval_queries, eval_qrels, self._docnos)
        if eval_queries is None or eval_qrels is None:
            logger.warning("[RepCONC][stage2] no eval data: validation and early stopping disabled")

        loader = get_dataloader(items, batch_size, shuffle=True, seed=self.seed)
        n_steps = total_steps if total_steps is not None else epochs * max(1, math.ceil(len(items) / batch_size))
        logger.info(f"[RepCONC][stage2] {len(items)} pairs, batch={batch_size}, steps={n_steps}, "
                    f"dynamic_negs={dynamic_negs}")

        try:
            best_metric = self._train_loop(
                n_steps, loader, optimizer,
                lambda batch: self._stage2_step(batch, optimizer, temperature, neg_index,
                                                dynamic_negs, encode_batch_size),
                tag="stage2", eval_queries=eval_queries, eval_qrels=eval_qrels,
                valid_every=valid_every, patience=patience, metric=metric,
                checkpoint_dir=checkpoint_dir, best_metric=best_metric,
                valids_since_improve=valids_since_improve, best_step=best_step)
        finally:
            self._set_gradient_checkpointing(False)
        del neg_index
        return best_metric

    def _recompute_codes(self) -> None:
        """(Re)compute the corpus codes as the unconstrained argmin
        assignments of the rotated corpus to the current centroids."""
        with torch.no_grad():
            self.pq.use_constraint = False
        try:
            x_rot = self._corpus_vecs @ self._rotation_np
            centroids = self.pq.centroids.detach().cpu().numpy()
            self._codes = _argmin_codes_np(x_rot, centroids)
        finally:
            self.pq.use_constraint = True

    def _build_dynamic_neg_index(self) -> faiss.Index:
        """An in-memory flat PQ index over the fixed stage-2 codes, used to
        retrieve dynamic negatives at every step (the official
        ``finetune_jpq`` convention). Its centroids are re-synced from the
        training model each step."""
        ensure_faiss_omp_compat()
        index = faiss.IndexPQ(self.d, self.M, self.nbits, faiss.METRIC_INNER_PRODUCT)
        index.is_trained = True
        self._sync_dynamic_neg_index(index)
        codes = np.ascontiguousarray(self._codes)
        packed = codes.reshape(-1) if self.nbits == 8 else pack_pq_codes(codes, self.nbits)
        faiss.copy_array_to_vector(packed, index.codes)
        index.ntotal = len(self._docnos)
        return index

    def _sync_dynamic_neg_index(self, index: faiss.Index) -> None:
        centroids = self.pq.centroids.detach().cpu().numpy()
        faiss.copy_array_to_vector(centroids.reshape(-1), index.pq.centroids)

    def _stage2_step(self, batch: list[dict], optimizer: torch.optim.Optimizer,
                     temperature: float, neg_index: faiss.Index,
                     dynamic_negs: int, encode_batch_size: int) -> float:
        B = len(batch)
        queries = [it["query"] for it in batch]
        pos_idx = np.array([self._docno2pos[it["docno"]] for it in batch], dtype=np.int64)

        q = self.model.encode_queries(queries, batch_size=encode_batch_size).to(self.device)   # [B, d] rotated
        pos_codes = torch.from_numpy(self._codes[pos_idx]).long().to(self.device)              # [B, M] fixed
        pos_dhat = self.pq.decode(pos_codes)                                                   # [B, d], grad via centroids

        # dynamic negatives from the current PQ index (centroids re-synced)
        with torch.no_grad():
            self._sync_dynamic_neg_index(neg_index)
            q_np = q.detach().cpu().numpy().astype(np.float32)
            _, dids = neg_index.search(q_np, dynamic_negs + 1)  # type: ignore
        neg_idx = np.empty((B, max(1, dynamic_negs)), dtype=np.int64)
        for b in range(B):
            cands = dids[b]
            cands = cands[cands != pos_idx[b]]
            neg_idx[b, :min(dynamic_negs, len(cands))] = cands[:dynamic_negs]
        neg_codes = torch.from_numpy(self._codes[neg_idx[:, :dynamic_negs]]).long().to(self.device)
        neg_dhat = self.pq.decode(neg_codes.reshape(-1, self.M)).reshape(B, dynamic_negs, self.pq.d)  # [B, K, d]

        sims_pos = (pos_dhat * q).sum(-1, keepdim=True) / temperature
        sims_neg = (neg_dhat * q.unsqueeze(1)).sum(-1) / temperature
        sims = torch.cat([sims_pos, sims_neg], dim=1)
        labels = torch.zeros(B, dtype=torch.long, device=self.device)
        loss = ranking_loss(sims, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return loss.item()

    # ------------------------------------------------------------- training loop

    def _set_gradient_checkpointing(self, enabled: bool) -> None:
        """Enable/disable activation checkpointing on the biencoder's torch modules.

        Training a batch through the encoder with gradients retains every
        intermediate activation (the attention-score matrices dominate: they
        scale ~quadratically in sequence length), so a full training batch of
        (query + positive + negative) texts needs far more GPU memory than the
        model itself. Checkpointing keeps only each layer's input/output and
        recomputes the rest on the backward pass: same gradients, ~6-8x less
        activation memory, at a cost of ~30% more encoder compute. It is a
        no-op for models without a ``gradient_checkpointing_enable`` API (and
        is only active while the module is in train mode).
        """
        for _, module in self.model.encoder_modules():
            if not hasattr(module, "gradient_checkpointing_enable"):
                continue
            if enabled:
                module.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                module.gradient_checkpointing_disable()

    def _train_loop(
        self,
        n_steps: int,
        loader,
        optimizer: torch.optim.Optimizer,
        step_fn,
        *,
        tag: str,
        eval_queries: pd.DataFrame | None,
        eval_qrels: pd.DataFrame | None,
        valid_every: int,
        patience: int,
        metric: str,
        checkpoint_dir: str,
        best_metric: float,
        valids_since_improve: int,
        best_step: int,
    ) -> float:
        data_loader_iter = iter(loader)
        early_stop = False
        running_loss = 0.0
        current_time = time.time()

        def _apply_validation(val_stats) -> None:
            """Compare a validation against the current best and checkpoint
            it when it is better (also used for the step-0 baseline, so a
            model that only gets worse in training can still be selected)."""
            nonlocal best_metric, valids_since_improve, best_step
            current = float(val_stats[metric])
            if current > best_metric:
                logger.info(f"[RepCONC][{tag}] new best {metric}: {best_metric:.6f} -> {current:.6f} "
                            f"(step {best_step} -> {self._step})")
                best_metric = current
                valids_since_improve = 0
                best_step = self._step
                _save_checkpoint(os.path.join(checkpoint_dir, "best.pt"), model=self.model,
                                 optimizer=optimizer, step=self._step,
                                 best_metric=best_metric, trainer_self=self)
            else:
                valids_since_improve += 1
                logger.info(f"[RepCONC][{tag}] no improvement in {valids_since_improve} validations "
                            f"({patience - valids_since_improve} until early stop)")

        if eval_queries is not None and eval_qrels is not None:
            val_stats = self._validation_step(eval_queries, eval_qrels)
            logger.info(f"[RepCONC][{tag}][val] at step {self._step} {str(val_stats)}")
            _apply_validation(val_stats)

        for _ in range(n_steps):
            try:
                batch = next(data_loader_iter)
            except StopIteration:
                data_loader_iter = iter(loader)
                batch = next(data_loader_iter)

            loss = step_fn(batch)
            running_loss += loss
            self._step += 1

            if self._step % 100 == 0:
                end_time = time.time()
                logger.info(f"[RepCONC][{tag}] step {self._step} ({end_time - current_time:.0f}s): "
                            f"running loss {running_loss / 100:.4f}")
                running_loss = 0.0
                current_time = end_time

            if valid_every and self._step % valid_every == 0:
                if eval_queries is not None and eval_qrels is not None:
                    val_stats = self._validation_step(eval_queries, eval_qrels)
                    logger.info(f"[RepCONC][{tag}][val] at step {self._step} {str(val_stats)}")
                    _apply_validation(val_stats)
                else:
                    logger.info(f"[RepCONC][{tag}] periodic checkpoint at step {self._step} (no eval data)")
                    _save_checkpoint(os.path.join(checkpoint_dir, "last.pt"), model=self.model,
                                     optimizer=optimizer, step=self._step,
                                     best_metric=best_metric, trainer_self=self)

            if valids_since_improve and valids_since_improve >= patience:
                logger.info(f"[RepCONC][{tag}] early stopping at step {self._step}: "
                            f"no improvement in {patience} validations (since step {best_step})")
                _save_checkpoint(os.path.join(checkpoint_dir, "last.pt"), model=self.model,
                                 optimizer=optimizer, step=self._step,
                                 best_metric=best_metric, trainer_self=self)
                best_path = os.path.join(checkpoint_dir, "best.pt")
                if os.path.isfile(best_path):
                    _load_checkpoint(best_path, model=self.model, optimizer=optimizer, trainer_self=self)
                    logger.info(f"[RepCONC][{tag}] reloaded best checkpoint from {best_path}")
                early_stop = True
                break

        if not early_stop:
            _save_checkpoint(os.path.join(checkpoint_dir, "last.pt"), model=self.model,
                             optimizer=optimizer, step=self._step,
                             best_metric=best_metric, trainer_self=self)
        self._best_metric = best_metric
        self._optimizer = optimizer
        return best_metric

    def _validation_step(self, eval_queries: pd.DataFrame, eval_qrels: pd.DataFrame,
                         topk: int = 1000):
        """Validate with an ADC retriever over the current centroids — the
        JPQ pattern of a temporary in-memory IndexPQ, cheap to rebuild.

        When a small validation corpus has been prepared (stage 1, see
        :meth:`_prepare_validation_corpus`), its documents are re-encoded
        with the *current* encoder and re-assigned to the *current*
        centroids at every validation (the official convention; the
        warm-up vectors/codes become stale as training progresses).
        Otherwise — stage 2, where the codes are fixed by design, or no
        ``corpus_texts`` were provided — the full corpus is validated with
        the stage-fixed codes and the current centroids."""
        start_time = time.time()
        self.model.set_train(False)
        try:
            centroids = self.pq.centroids.detach().cpu().numpy()
            rotation = self.pq.rotation.detach().cpu().numpy()
            if self._val_positions is not None:
                with torch.no_grad():
                    x = self._corpus_vecs[self._val_positions].copy()
                    rows = [r for r, t in enumerate(self._val_texts) if t is not None]
                    for i in pt.tqdm(range(0, len(rows), 256), desc="chunk"):
                        sel = rows[i:i + 256]
                        # no grad here
                        emb = self.biencoder.encode_docs_torch(
                            [self._val_texts[r] for r in sel], batch_size=len(sel))
                        x[sel] = emb.detach().cpu().numpy().astype(np.float32)
                x_rot = np.ascontiguousarray(x @ rotation, dtype=np.float32)
                docnos = self._val_docnos
                codes = _argmin_codes_np(x_rot, centroids)
            else:
                docnos = self._docnos
                codes = self._codes
            retr = (self.biencoder.query_encoder() >> RepCONCRetrieverPQ(
                docnos, codes, centroids, rotation=rotation,
                topk=topk, name="RepCONC-val"))
            rtr = pt.Evaluate(retr(eval_queries), eval_qrels,
                              metrics=[RR@10, Recall@1000, nDCG@10])
        finally:
            self.model.set_train(True)
        logger.info(f"[RepCONC] validation took {time.time() - start_time:.1f}s")
        return rtr

    # ------------------------------------------------------------------- fit

    def fit(
        self,
        triples: Iterable[dict],
        stage2_pairs: Iterable[dict] | None = None,
        *,
        pq_sample_size: int = 10_000,
        warmup_file: str | None = None,
        stage1_kwargs: dict | None = None,
        stage2_kwargs: dict | None = None,
    ) -> None:
        """Warm up, train stage 1 on ``triples``, and (optionally) train
        stage 2 on ``stage2_pairs``.

        Args:
            triples: stage-1 text triples (see :meth:`train_stage1`).
            stage2_pairs: stage-2 (query, docno) pairs (see
                :meth:`train_stage2`). If None, stage 2 is skipped.
            pq_sample_size: corpus sample size for the OPQ+PQ warm-up.
            warmup_file: where to cache the OPQ+PQ warm-up state (``.npz``)
                for reuse across runs — see :meth:`_warmup`.
            stage1_kwargs / stage2_kwargs: keyword arguments passed to
                :meth:`train_stage1` / :meth:`train_stage2`.
        """
        start_time = time.time()
        self._warmup(sample_size=pq_sample_size, warmup_file=warmup_file)
        self.train_stage1(triples, **(stage1_kwargs or {}))
        if stage2_pairs is not None:
            self.train_stage2(stage2_pairs, **(stage2_kwargs or {}))
        self.model.set_train(False)
        self.fitted = True
        logger.info(f"[RepCONC] fit complete in {time.time() - start_time:.0f}s")

    # ------------------------------------------------------------ checkpoints

    def save_checkpoint(self, path: str) -> None:
        """Save the current training state (model, PQ, optimizer, RNG) to
        ``path`` (a ``torch.save`` dict; see
        :mod:`pyterrier_dr.repconc.checkpointing`)."""
        if self.model is None:
            raise ValueError("nothing to checkpoint: the trainer has not been warmed up")
        _save_checkpoint(path, model=self.model, optimizer=self._optimizer,
                         step=self._step, best_metric=self._best_metric, trainer_self=self)

    def load_checkpoint(self, path: str) -> tuple[int, float]:
        """Load a checkpoint previously written by :meth:`save_checkpoint`.

        The optimizer state is restored into the *current* optimizer, so the
        checkpoint must come from the same stage. Returns ``(step,
        best_metric)``.
        """
        if self.model is None:
            raise ValueError("load a checkpoint only after warm-up (call _warmup/fit/train_stage*)")
        step, best_metric = _load_checkpoint(path, model=self.model,
                                             optimizer=self._optimizer, trainer_self=self)
        self._step, self._best_metric = step, best_metric
        return step, best_metric

    # ----------------------------------------------------------------- export

    def repconc_index(self, dest: str, nlist: int = 1, nprobe: int = 10,
                      corpus_text: Iterable[str] | Iterable[dict] | None = None) -> RepCONCIndex:
        """Build a searchable :class:`RepCONCIndex` from the trained model.

        Args:
            dest: destination directory (overwritten if it exists).
            nlist: number of IVF clusters (``1`` = flat PQ, the default —
                matching the official evaluation's degenerate IVF).
            nprobe: IVF probes per query (stored in the index metadata).
            corpus_text: document texts to re-encode with the *trained*
                document encoder before quantisation (the official
                evaluation's convention). Either:

                * an iterable of texts, in index docno order (every index
                  docno must be covered), or
                * an iterable of ``{"docno": ..., "text": ...}`` dicts —
                  the standard PyTerrier ``Indexer.index()`` input format —
                  where each text is matched to its index position by docno,
                  so the order does not matter.

                Index docnos without a text fall back to the
                :class:`FlexIndex` vectors (produced by the *pre-training*
                encoder). If None, the FlexIndex vectors are used for all
                documents — a documented deviation, since FlexIndex stores
                vectors rather than text.

        Returns:
            The built :class:`RepCONCIndex`.
        """
        if self.model is None or self.pq is None:
            raise ValueError("RepCONCTrainer not fitted (call fit/train_stage1 first)")
        docnos = self._docnos
        centroids = self.pq.centroids.detach().cpu().numpy()
        rotation = self.pq.rotation.detach().cpu().numpy()
        N = len(docnos)

        # resolve corpus_text into {index position: text}; positions without a
        # text fall back to the pre-training FlexIndex vectors
        texts_by_pos: dict[int, str] = {}
        if corpus_text is not None:
            if isinstance(corpus_text, dict):
                raise ValueError("corpus_text must be an iterable of texts or an iterable of "
                                 "'docno'/'text' dicts, not a single dict")
            n_strs = 0
            n_dicts = 0
            for rec in corpus_text:
                if isinstance(rec, dict):
                    if "docno" not in rec or "text" not in rec:
                        raise ValueError(f"corpus_text dict items must have 'docno' and 'text' keys: {rec!r}")
                    pos = self._docno2pos.get(str(rec["docno"]))
                    if pos is None:
                        logger.warning(f"[RepCONC] corpus docno {rec['docno']!r} not in the index; skipping")
                        continue
                    texts_by_pos[pos] = str(rec["text"])
                    n_dicts += 1
                elif isinstance(rec, str):
                    if n_strs >= N:
                        raise ValueError(f"corpus_text must have {N} texts, got {n_strs + 1}")
                    texts_by_pos[n_strs] = rec
                    n_strs += 1
                else:
                    raise ValueError(f"corpus_text items must be str or dicts with 'docno'/'text' "
                                     f"keys, got {type(rec).__name__}: {rec!r}")
            if n_strs and n_dicts:
                raise ValueError("corpus_text must be either all texts (in index docno order) "
                                 "or all {'docno', 'text'} dicts")
            if n_strs and n_strs != N:
                raise ValueError(f"corpus_text must have {N} texts, got {n_strs}")
            if not texts_by_pos:
                raise ValueError("corpus_text is empty: no texts to re-encode")
            if n_dicts and len(texts_by_pos) < N:
                logger.warning(f"[RepCONC] {N - len(texts_by_pos)} index docnos have no corpus text; "
                               "their vectors fall back to the pre-training FlexIndex vectors")

        if texts_by_pos:
            # start from the pre-training vectors, replacing the re-encoded
            # positions (in index order, chunked)
            x_rot = np.empty((N, self.d), dtype=np.float32)
            x_rot[:] = self._corpus_vecs
            positions = sorted(texts_by_pos)
            encode_chunk = 256
            for i in pt.tqdm(range(0, len(positions), encode_chunk),
                             desc="[RepCONC] re-encoding corpus", unit="chunk"):
                sel = positions[i:i + encode_chunk]
                with torch.no_grad():
                    chunk = self.biencoder.encode_docs_torch(
                        [texts_by_pos[p] for p in sel], batch_size=encode_chunk)
                x_rot[sel] = chunk.detach().cpu().numpy().astype(np.float32)
            x_rot = x_rot @ rotation
        else:
            x_rot = self._corpus_vecs @ rotation
        x_rot = np.ascontiguousarray(x_rot, dtype=np.float32)

        with torch.no_grad():
            self.pq.use_constraint = False
        try:
            # final index codes are the unconstrained (argmin) assignments,
            # as in the official evaluation (use_constraint=False)
            codes = _argmin_codes_np(x_rot, centroids)
        finally:
            self.pq.use_constraint = True

        logger.info(f"[RepCONC] building RepCONCIndex at {dest} (nlist={nlist}, nprobe={nprobe})")
        return RepCONCIndex.build(
            dest,
            docnos=docnos,
            codes=codes,
            centroids=centroids,
            rotation=rotation,
            x_rot=x_rot if nlist > 1 else None,
            nlist=nlist,
            nprobe=nprobe,
            mode=IndexingMode.overwrite,
        )
