"""End-to-end tests of the RepCONC trainer on a small synthetic corpus (CPU).

Toy setup: a hashed bag-of-words bi-encoder (a single ``nn.Embedding``), and a
320-document corpus in which document ``i`` contains the topic words
``w{i}_0``/``w{i}_1`` and query ``i`` shares those words with document ``i``.
The relevance structure is therefore learnable, and after a short stage-1
training run the encoder's dense retrieval (and the PQ index built from it)
recovers the positives.

All trainers start from the same deterministic initial encoder weights, so a
single FlexIndex (holding the *pre-training* document vectors) is valid for
every fresh trainer.
"""
import os
import tempfile
import unittest
import zlib

import numpy as np
import pandas as pd
import torch

# NB: pyterrier_dr (which loads torch) must be imported before faiss; on macOS
# the two bundled OpenMP runtimes conflict if faiss's is loaded first (see
# pyterrier_dr.util.ensure_faiss_omp_compat).
from pyterrier_dr import FlexIndex
from pyterrier_dr.biencoder import BiEncoder
from pyterrier_dr.repconc import RepCONCTrainer, RepCONCIndex
from pyterrier_dr.repconc.retriever import RepCONCRetriever
from pyterrier_dr.repconc.data import normalize_stage1, get_dataloader
from pyterrier_dr.repconc.train import _hardneg_topk_mask

D, M, NBITS, VOCAB, NDOCS = 64, 8, 4, 4096, 320
TOPIC = 2  # topic words shared between each query and its positive document


def _tok_id(tok: str) -> int:
    # stable (process-independent) token -> bucket hash
    return zlib.crc32(tok.encode('utf-8')) % VOCAB


class ToyBiEncoder(BiEncoder):
    """A small in-memory bi-encoder: mean of hashed token embeddings."""

    def __init__(self, d=D, seed=0):
        super().__init__(verbose=False)
        g = torch.Generator().manual_seed(seed)
        self.model = torch.nn.Embedding(VOCAB, d)
        with torch.no_grad():
            self.model.weight.copy_(torch.randn(VOCAB, d, generator=g) / np.sqrt(d))

    def _enc(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for t in texts:
            toks = [_tok_id(w) for w in str(t).split()]
            out.append(self.model(torch.tensor(toks)).mean(0) if toks else torch.zeros(D))
        return torch.stack(out)

    def encode_queries_torch(self, texts, batch_size=None):
        return self._enc(texts)

    def encode_docs_torch(self, texts, batch_size=None):
        return self._enc(texts)

    def encode_docs(self, texts, batch_size=None):
        with torch.no_grad():
            return self._enc(texts).numpy()

    def __str__(self):
        return "ToyBiEncoder"


class _Corpus:
    """The shared synthetic corpus (built once)."""

    doc_words = None
    doc_texts = None
    flex = None

    @classmethod
    def build(cls, path):
        if cls.flex is not None:
            return
        rng = np.random.default_rng(7)
        cls.doc_words = []
        cls.doc_texts = []
        for i in range(NDOCS):
            words = [f"w{i}_0", f"w{i}_1"] + [f"filler_{int(x)}" for x in rng.integers(0, 50, size=4)]
            cls.doc_words.append(words)
            cls.doc_texts.append(" ".join(words))
        bi = ToyBiEncoder()
        flex = FlexIndex(path, verbose=False)
        flex.indexer(mode='overwrite').index(
            [{'docno': f"doc{i}", 'doc_vec': bi.encode_docs([t])[0]} for i, t in enumerate(cls.doc_texts)])
        cls.flex = flex

    @classmethod
    def query_text(cls, i):
        return f"q{i} " + " ".join(cls.doc_words[i][:TOPIC])

    @classmethod
    def triples(cls, n=NDOCS, with_docnos=False):
        out = []
        for i in range(n):
            item = {"qid": f"q{i}", "query": cls.query_text(i),
                    "doc_id_a": cls.doc_texts[i],
                    "doc_id_b": [cls.doc_texts[(i + 1) % NDOCS], cls.doc_texts[(i + 2) % NDOCS]]}
            if with_docnos:
                item["pos_docno"] = f"doc{i}"
                item["neg_docnos"] = [f"doc{(i + 1) % NDOCS}", f"doc{(i + 2) % NDOCS}"]
            out.append(item)
        return out

    @classmethod
    def corpus_texts(cls):
        return {f"doc{i}": t for i, t in enumerate(cls.doc_texts)}

    @classmethod
    def pairs(cls, n=16):
        return [{"qid": f"q{i}", "query": cls.query_text(i), "doc_id_a": f"doc{i}"}
                for i in range(0, n * 4, 4)]

    @classmethod
    def eval_frames(cls, i0=300, n=8):
        idxs = list(range(i0, i0 + n))
        q = pd.DataFrame({"qid": [f"q{i}" for i in idxs],
                          "query": [cls.query_text(i) for i in idxs]})
        r = pd.DataFrame({"qid": [f"q{i}" for i in idxs],
                          "docno": [f"doc{i}" for i in idxs], "label": [1] * n})
        return q, r


class TestRepCONCTrainer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp("repconc_train_test")
        _Corpus.build(f"{cls.tmp}/flex")

    def _trainer(self):
        return RepCONCTrainer(ToyBiEncoder(), _Corpus.flex, M=M, nbits=NBITS, device='cpu', seed=3)

    # ------------------------------------------------------------------ stage 1

    def test_stage1_loss_decreases(self):
        """Overfitting a fixed batch of triples must reduce the stage-1 loss."""
        trainer = self._trainer()
        trainer._warmup()
        items = normalize_stage1(_Corpus.triples(8))
        loader = get_dataloader(items, batch_size=8, shuffle=False, seed=3)
        opt = torch.optim.AdamW([
            {"params": trainer.model.encoder_parameters(), "lr": 5e-3},
            {"params": [trainer.pq.centroids], "lr": 1e-2}], weight_decay=0.0)
        trainer.model.set_train(True)
        losses = []
        it = iter(loader)
        for _ in range(40):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            losses.append(trainer._stage1_step(batch, opt, 1.0, 0.2, None, 32))
        self.assertLess(losses[-1], 0.5 * losses[0], f"loss did not decrease: {losses}")

    # ------------------------------------------- hard negatives / validation

    def test_stage1_hardneg_mining_cache_and_small_validation(self):
        """Stage 1 with docnos: mined hard negatives (qrels excluded, cached
        to disk), and validation over the small re-encoded candidate corpus."""
        trainer = self._trainer()
        ckpt_dir = f"{self.tmp}/ckpt_hn"
        hn_file = f"{self.tmp}/hardnegs.npz"
        eval_queries, eval_qrels = _Corpus.eval_frames()
        trainer.train_stage1(_Corpus.triples(with_docnos=True),
                             total_steps=6, batch_size=8,
                             lr_encoder=5e-3, lr_centroid=1e-2, lambda_mse=0.2,
                             hardneg_topk=4, hardneg_pool=8, hardneg_per_query=4,
                             valid_topk=8, valid_every=3, patience=3,
                             eval_queries=eval_queries, eval_qrels=eval_qrels,
                             corpus_texts=_Corpus.corpus_texts(), hardneg_file=hn_file,
                             checkpoint_dir=ckpt_dir)

        # the small validation corpus: union of top-8 warm-up retrievals over
        # the 8 eval queries (re-encoded + re-assigned at every validation)
        self.assertIsNotNone(trainer._val_positions)
        self.assertLessEqual(len(trainer._val_positions), 8 * 8)
        # the step-0 (warm-up) baseline must have been compared against best
        # and checkpointed, even though training made things worse
        self.assertTrue(os.path.isfile(os.path.join(ckpt_dir, "best.pt")))

        # the cache was written and is consistent
        with np.load(hn_file, allow_pickle=False) as z:
            self.assertEqual(z["qids"].tolist(), [f"q{i}" for i in range(NDOCS)])
            docnos = z["docnos"]
        # the cache stores the full mined pool (pool=8 here), not the K sample
        self.assertEqual(docnos.shape, (NDOCS, 8))
        # mined pools never contain the query's own positive
        for i in range(NDOCS):
            for p in docnos[i]:
                if p >= 0:
                    self.assertNotEqual(int(p), i)

    def test_stage1_hardneg_cache_reuse(self):
        """A second run with the same (consistent) cache file reuses it
        without re-mining (a re-mine would overwrite the file)."""
        hn_file = f"{self.tmp}/hardnegs_reuse.npz"
        t1 = self._trainer()
        t1.train_stage1(_Corpus.triples(with_docnos=True),
                        total_steps=1, batch_size=8,
                        lambda_mse=0.2, hardneg_per_query=4,
                        corpus_texts=_Corpus.corpus_texts(), hardneg_file=hn_file)
        with np.load(hn_file, allow_pickle=False) as z:
            first = z["docnos"].copy()

        t2 = self._trainer()

        def _no_remine(*args, **kwargs):
            raise AssertionError("hard negatives were re-mined instead of "
                                 "loaded from the cache")
        t2._mine_hard_negatives = _no_remine
        t2.train_stage1(_Corpus.triples(with_docnos=True),
                        total_steps=1, batch_size=8,
                        lambda_mse=0.2, hardneg_per_query=4,
                        corpus_texts=_Corpus.corpus_texts(), hardneg_file=hn_file)
        with np.load(hn_file, allow_pickle=False) as z:
            self.assertTrue(np.array_equal(first, z["docnos"]))

    def test_warmup_cache_roundtrip(self):
        """A second trainer reuses the cached OPQ+PQ state (rotation,
        centroids) and the cached codes without retraining."""
        import pyterrier_dr.repconc.train as repconc_train
        from unittest import mock
        t1 = self._trainer()
        warmup_file = f"{self.tmp}/opq_pq_roundtrip.npz"
        t1._warmup(warmup_file=warmup_file)
        self.assertTrue(os.path.isfile(warmup_file))
        with np.load(warmup_file, allow_pickle=False) as z:
            self.assertIn(f"sample{NDOCS}", z["params"].tobytes().decode())

        t2 = self._trainer()
        with mock.patch.object(repconc_train.ProductQuantizerFAISSIndexPQOPQ, "fit",
                               side_effect=AssertionError(
                                   "OPQ+PQ was retrained instead of "
                                   "loaded from the cache")):
            t2._warmup(warmup_file=warmup_file)
        np.testing.assert_array_equal(t2._rotation_np, t1._rotation_np)
        np.testing.assert_array_equal(t2._codes, t1._codes)
        torch.testing.assert_close(t2.pq.centroids, t1.pq.centroids)

    def test_warmup_cache_inconsistent_params(self):
        """A different sample size invalidates the cache: the warm-up
        retrains and overwrites the file. (The sample must stay >= 256:
        faiss's OPQ rotation clusters 256 centres, so smaller samples
        cannot train at all.)"""
        t1 = self._trainer()
        warmup_file = f"{self.tmp}/opq_pq_mismatch.npz"
        t1._warmup(sample_size=NDOCS, warmup_file=warmup_file)
        t2 = self._trainer()
        t2._warmup(sample_size=300, warmup_file=warmup_file)  # must retrain
        with np.load(warmup_file, allow_pickle=False) as z:
            self.assertIn("sample300", z["params"].tobytes().decode())

    def test_warmup_cache_corrupt(self):
        """A corrupt cache file is skipped (with a warning) and the warm-up
        retrains over it."""
        warmup_file = f"{self.tmp}/opq_pq_corrupt.npz"
        with open(warmup_file, "wb") as f:
            f.write(b"not an npz file")
        trainer = self._trainer()
        trainer._warmup(warmup_file=warmup_file)  # must not raise
        with np.load(warmup_file, allow_pickle=False) as z:
            self.assertEqual(z["rotation"].shape, (D, D))
            self.assertEqual(z["centroids"].shape, (M, 2 ** NBITS, D // M))

    def test_warmup_cache_codes_missing(self):
        """A rotation+centroids-only cache still skips the OPQ+PQ training;
        the codes are recomputed and the cache re-saved complete."""
        import pyterrier_dr.repconc.train as repconc_train
        from unittest import mock
        t1 = self._trainer()
        warmup_file = f"{self.tmp}/opq_pq_nocodes.npz"
        t1._warmup(warmup_file=warmup_file)
        # strip the codes key, keeping params/fingerprint/rotation/centroids
        stripped = f"{self.tmp}/opq_pq_nocodes_stripped.npz"
        with np.load(warmup_file, allow_pickle=False) as z:
            np.savez(stripped, params=z["params"], fingerprint=z["fingerprint"],
                     rotation=z["rotation"], centroids=z["centroids"])
        os.replace(stripped, warmup_file)

        t2 = self._trainer()
        with mock.patch.object(repconc_train.ProductQuantizerFAISSIndexPQOPQ, "fit",
                               side_effect=AssertionError(
                                   "OPQ+PQ was retrained instead of "
                                   "loaded from the cache")):
            t2._warmup(warmup_file=warmup_file)
        np.testing.assert_array_equal(t2._codes, t1._codes)
        with np.load(warmup_file, allow_pickle=False) as z:
            self.assertIn("codes", z)  # the cache was completed

    def test_stage1_false_negative_mask(self):
        """A document that is a positive of the row's query (training qrels)
        is masked as an in-batch / explicit / mined candidate."""
        trainer = self._trainer()
        batch = [
            {"query": "q0", "pos": "t0", "negs": ["t3"], "hardneg_texts": [],
             "hardneg_docnos": ["doc10"], "pos_docno": "doc0",
             "neg_docnos": ["doc3"], "qid": "q0"},
            {"query": "q0", "pos": "t5", "negs": ["t4"], "hardneg_texts": [],
             "hardneg_docnos": ["doc5"], "pos_docno": "doc5",
             "neg_docnos": ["doc4"], "qid": "q0"},
        ]
        # layout, per row b: [pos_b, rand_b..., hard_b...]:
        # row 0: idx0=doc0(pos), idx1=doc3(rand), idx2=doc10(hard)
        # row 1: idx3=doc5(pos), idx4=doc4(rand), idx5=doc5(hard, is a qrel!)
        starts = [0, 3]
        pos_docnos = ["doc0", "doc5"]
        rand_docnos = [["doc3"], ["doc4"]]
        hard_docnos = [["doc10"], ["doc5"]]
        qrels = {"q0": {"doc0", "doc5"}}
        mask = trainer._stage1_static_mask(batch, starts, pos_docnos, rand_docnos,
                                           hard_docnos, qrels)
        expected = np.array([
            [True, False],   # doc0: pos for row 0; in-batch FN for row 1 (qrel)
            [True, False],   # doc3: row 0's random neg (own row only)
            [True, False],   # doc10: row 0's hard neg (not a qrel)
            [False, True],   # doc5: in-batch FN for row 0 (qrel); pos for row 1
            [False, True],   # doc4: row 1's random neg (own row only)
            [False, False],  # doc5: row 1's mined hard neg IS a qrel -> masked
        ])
        np.testing.assert_array_equal(mask.cpu().numpy(), expected)

    def test_stage1_batch_scope_mask(self):
        """candidate_scope='batch' (the official composition): every document
        of the batch is a candidate for every query, except documents that
        are positives of the query (FN masking still applies)."""
        trainer = self._trainer()
        batch = [
            {"query": "q0", "pos": "t0", "negs": ["t3"], "hardneg_texts": [],
             "hardneg_docnos": ["doc10"], "pos_docno": "doc0",
             "neg_docnos": ["doc3"], "qid": "q0"},
            {"query": "q1", "pos": "t1", "negs": ["t4"], "hardneg_texts": [],
             "hardneg_docnos": ["doc5"], "pos_docno": "doc1",
             "neg_docnos": ["doc4"], "qid": "q1"},
        ]
        starts = [0, 3]
        pos_docnos = ["doc0", "doc1"]
        rand_docnos = [["doc3"], ["doc4"]]
        hard_docnos = [["doc10"], ["doc5"]]
        # doc5 is a positive of q1 (and of no other query in the batch)
        qrels = {"q0": {"doc0"}, "q1": {"doc1", "doc5"}}
        mask = trainer._stage1_static_mask(batch, starts, pos_docnos, rand_docnos,
                                           hard_docnos, qrels, scope="batch")
        expected = np.array([
            [True, True],   # doc0: row 0's pos
            [True, True],   # doc3: row 0's random neg, candidate for both
            [True, True],   # doc10: row 0's hard neg, candidate for both
            [True, True],   # doc1: row 1's pos
            [True, True],   # doc4: row 1's random neg, candidate for both
            [True, False],  # doc5: row 1's hard neg IS a qrel of q1 -> masked
        ])
        np.testing.assert_array_equal(mask.cpu().numpy(), expected)

    def test_stage1_batch_scope_training(self):
        """candidate_scope='batch' trains (finite loss), and unknown scopes
        are rejected before any step runs."""
        trainer = self._trainer()
        triples = _Corpus.triples(with_docnos=True)
        trainer.train_stage1(triples, total_steps=2, batch_size=8,
                             lambda_mse=0.2, candidate_scope="batch")
        with self.assertRaises(ValueError):
            trainer.train_stage1(triples, total_steps=1, batch_size=8,
                                 lambda_mse=0.2, candidate_scope="bogus")

    def test_stage1_official_scope_mask_and_topk(self):
        """candidate_scope='official' (the official objective): the candidate
        population is every document of the batch; false-negative and
        duplicate documents are masked; the dynamic top-k keeps, per query,
        the positive plus the hardest candidates of the *whole* population
        (other rows' negatives can be selected)."""
        trainer = self._trainer()
        batch = [
            {"query": "q0", "pos": "t0", "negs": ["t3"], "hardneg_texts": ["t4", "t7"],
             "hardneg_docnos": ["doc4", "doc7"], "pos_docno": "doc0",
             "neg_docnos": ["doc3"], "qid": "q0"},
            {"query": "q1", "pos": "t5", "negs": ["t6"], "hardneg_texts": ["t7", "t8"],
             "hardneg_docnos": ["doc7", "doc8"], "pos_docno": "doc5",
             "neg_docnos": ["doc6"], "qid": "q1"},
        ]
        # layout, per row b: [pos_b, rand_b..., hard_b...]:
        # idx0=doc0(pos0) idx1=doc3 idx2=doc4 idx3=doc7
        # idx4=doc5(pos1) idx5=doc6 idx6=doc7(dup) idx7=doc8
        starts = [0, 4]
        pos_docnos = ["doc0", "doc5"]
        rand_docnos = [["doc3"], ["doc6"]]
        hard_docnos = [["doc4", "doc7"], ["doc7", "doc8"]]
        hard_cols = [[2, 3], [6, 7]]
        docnos_flat = ["doc0", "doc3", "doc4", "doc7", "doc5", "doc6", "doc7", "doc8"]
        # doc5 is a positive of q0 (multi-positive qrels): it is row 1's own
        # positive but a false negative for query 0
        trainer._qrels_by_qid = {"q0": {"doc0", "doc5"}, "q1": {"doc5"}}
        sims = torch.tensor([
            [1.0, 0.1],   # doc0  (pos0)
            [0.5, 0.9],   # doc3
            [0.4, 0.2],   # doc4
            [0.3, 0.8],   # doc7
            [0.9, 1.0],   # doc5  (pos1; FN for q0)
            [0.7, 0.0],   # doc6
            [0.6, 0.95],  # doc7  (duplicate occurrence -> masked)
            [0.2, 0.5],   # doc8
        ])
        mask = trainer._stage1_candidate_mask(batch, starts, pos_docnos, rand_docnos,
                                              hard_docnos, hard_cols, docnos_flat, sims,
                                              "official", hardneg_topk=2)
        self.assertEqual(tuple(mask.shape), (8, 2))
        expected = np.array([
            [True, False],  # doc0: pos0; q1's top-2 are doc3/doc7, not doc0 (0.1)
            [True, True],   # doc3: hardest for q1 (0.9); 2nd-hardest for q0 (0.5)
            [False, False], # doc4
            [False, True],  # doc7: 2nd-hardest for q1 (0.8)
            [False, True],  # doc5: pos1 (kept); FN for q0 (masked)
            [True, False],  # doc6: hardest for q0 (0.7)
            [False, False], # doc7 duplicate: masked for both queries
            [False, False], # doc8
        ])
        np.testing.assert_array_equal(mask.cpu().numpy(), expected)

    def test_stage1_gradcache_matches_single_graph(self):
        """GradCache mode must produce the same parameter gradients as the
        single-graph step (lambda=0, deterministic encoder): the loss, the
        straight-through policy and the centroid path are identical."""
        triples = _Corpus.triples(with_docnos=True)
        t_sg = self._trainer()
        t_sg.train_stage1(triples, total_steps=1, batch_size=8,
                          lambda_mse=0.0, candidate_scope="official",
                          hardneg_topk=2, hardneg_pool=8, hardneg_per_query=4,
                          corpus_texts=_Corpus.corpus_texts())
        t_gc = self._trainer()
        t_gc.train_stage1(triples, total_steps=1, batch_size=8,
                          lambda_mse=0.0, candidate_scope="official",
                          hardneg_topk=2, hardneg_pool=8, hardneg_per_query=4,
                          use_gradcache=True, cache_chunk_size=3,
                          corpus_texts=_Corpus.corpus_texts())
        p1 = dict(t_sg.model.named_parameters())
        p2 = dict(t_gc.model.named_parameters())
        self.assertEqual(set(p1), set(p2))
        n = 0
        for name, param in p1.items():
            if param.grad is None:
                self.assertIsNone(p2[name].grad)
                continue
            n += 1
            torch.testing.assert_close(p2[name].grad, param.grad, rtol=1e-4, atol=1e-5)
        self.assertGreater(n, 0)

    def test_stage1_official_end_to_end(self):
        """candidate_scope='official' runs end-to-end (both step modes), and
        bad gradcache parameters are rejected."""
        triples = _Corpus.triples(with_docnos=True)
        common = dict(total_steps=3, batch_size=8, lambda_mse=0.2,
                      candidate_scope="official", hardneg_topk=2,
                      hardneg_pool=8, hardneg_per_query=4,
                      corpus_texts=_Corpus.corpus_texts())
        t = self._trainer()
        t.train_stage1(triples, use_gradcache=False, **common)
        self.assertEqual(t._step, 3)
        t2 = self._trainer()
        t2.train_stage1(triples, use_gradcache=True, cache_chunk_size=2, **common)
        self.assertEqual(t2._step, 3)
        with self.assertRaises(ValueError):
            self._trainer().train_stage1(triples, use_gradcache=True,
                                         cache_chunk_size=0, **common)

    def test_hardneg_topk_mask(self):
        """Only the top-k most similar mined hard negatives stay active."""
        Ntot, B, K = 5, 2, 3
        # docs 0..1 are in-batch (row b's pos is doc b); docs 2..4 are hard negs
        sims = torch.tensor([[1.0, 0.5],      # doc0
                             [0.1, 0.2],      # doc1
                             [0.9, 0.8],      # hard0
                             [0.7, 0.1],      # hard1
                             [0.3, 0.6]])     # hard2
        mask = torch.ones((Ntot, B), dtype=torch.bool)
        hard_cols = [[2, 3, 4], [2, 3, 4]]
        out = _hardneg_topk_mask(sims, mask, hard_cols, k=2)
        expected = torch.tensor([
            [True, True],
            [True, True],
            [True, True],   # hard0: top-2 for both rows
            [True, False],  # hard1: 2nd for row 0, not for row 1
            [False, True],  # hard2: not for row 0, 2nd for row 1
        ])
        np.testing.assert_array_equal(out.cpu().numpy(), expected.numpy())
        # k=None / k=0 is a no-op (same tensor, no clone)
        self.assertIs(_hardneg_topk_mask(sims, mask, hard_cols, None), mask)
        self.assertIs(_hardneg_topk_mask(sims, mask, hard_cols, 0), mask)

    def test_fit_stage1_stage2_index_retrieval(self):
        """Full two-stage flow: train, build an index (re-encoding the corpus
        with the trained encoder), and retrieve the positives."""
        bi = ToyBiEncoder()
        trainer = RepCONCTrainer(bi, _Corpus.flex, M=M, nbits=NBITS, device='cpu', seed=3)
        eval_queries, eval_qrels = _Corpus.eval_frames()
        trainer.train_stage1(_Corpus.triples(), total_steps=40, batch_size=8,
                             lr_encoder=5e-3, lr_centroid=1e-2, lambda_mse=0.2,
                             eval_queries=eval_queries, eval_qrels=eval_qrels,
                             valid_every=20, patience=3)
        # stage 2 keeps the codes fixed while the centroids keep moving, so
        # (as in the official stage-2 script) it needs a much smaller LR than
        # stage 1: large centroid updates would invalidate the fixed codes
        trainer.train_stage2(_Corpus.pairs(), total_steps=4, batch_size=8,
                             lr_query=5e-4, lr_centroid=1e-3,
                             eval_queries=eval_queries, eval_qrels=eval_qrels,
                             valid_every=2, patience=3)
        self.assertIsNotNone(trainer.model)
        self.assertIsNotNone(trainer.pq)

        idx = trainer.repconc_index(f"{self.tmp}/idx", corpus_text=_Corpus.doc_texts)
        self.assertEqual(len(idx), NDOCS)

        # text-based retrieval: positives should be in the top-3
        res = RepCONCRetriever(bi, idx, topk=5)(eval_queries.copy())
        self.assertEqual(len(res), 8 * 5)
        hits = 0
        for i in range(300, 308):
            sub = res[res["qid"] == f"q{i}"].sort_values("rank")
            self.assertEqual(len(sub), 5)
            self.assertTrue(set(sub["docno"]) <= set(f"doc{j}" for j in range(NDOCS)))
            if f"doc{i}" in sub["docno"].head(3).tolist():
                hits += 1
        self.assertGreaterEqual(hits, 6, f"only {hits}/8 positives in top-3")

        # flat and PQ retrievers agree on the (reconstructed) documents
        topics = eval_queries.copy()
        topics["query_vec"] = bi.encode_queries(topics["query"].tolist()).tolist()
        res_flat = idx.retriever_flat(topk=5)(topics)
        res_pq = idx.retriever_pq(topk=5)(topics)
        self.assertEqual(res_flat["docno"].astype(str).tolist(), res_pq["docno"].astype(str).tolist())
        np.testing.assert_allclose(res_flat["score"].to_numpy(), res_pq["score"].to_numpy(), atol=1e-4)

        # a reloaded index retrieves the same documents
        idx2 = RepCONCIndex(f"{self.tmp}/idx")
        res2 = idx2.retriever_pq(topk=5)(topics)
        self.assertEqual(res_pq["docno"].astype(str).tolist(), res2["docno"].astype(str).tolist())

    def test_repconc_index_corpus_text_iterdict(self):
        """``corpus_text`` may be an iterable of ``{'docno', 'text'}`` dicts in
        any order (the standard PyTerrier ``Indexer.index()`` input format);
        it must produce the same index as the ordered-texts form. Unknown
        docnos are skipped and index docnos without a text fall back to the
        pre-training FlexIndex vectors."""
        trainer = self._trainer()
        trainer.train_stage1(_Corpus.triples(), total_steps=8, batch_size=8,
                             lr_encoder=5e-3, lr_centroid=1e-2, lambda_mse=0.2)
        idx_str = trainer.repconc_index(f"{self.tmp}/idx_str", corpus_text=_Corpus.doc_texts)
        records = [{"docno": f"doc{i}", "text": t} for i, t in enumerate(_Corpus.doc_texts)]
        idx_dict = trainer.repconc_index(f"{self.tmp}/idx_dict", corpus_text=records[::-1])
        self.assertEqual(list(idx_str.docnos.fwd), list(idx_dict.docnos.fwd))
        np.testing.assert_array_equal(np.asarray(idx_str.codes), np.asarray(idx_dict.codes))
        np.testing.assert_array_equal(np.asarray(idx_str.subvecs), np.asarray(idx_dict.subvecs))

        # an unknown docno is skipped; a missing docno falls back (no crash,
        # the full index is still built)
        partial = records[1:] + [{"docno": "doc9999", "text": "not in the index"}]
        idx_part = trainer.repconc_index(f"{self.tmp}/idx_part", corpus_text=partial)
        self.assertEqual(len(idx_part), NDOCS)

        # malformed inputs are rejected
        with self.assertRaises(ValueError):
            trainer.repconc_index(f"{self.tmp}/idx_bad", corpus_text=[{"docno": "doc0"}])
        with self.assertRaises(ValueError):
            trainer.repconc_index(f"{self.tmp}/idx_bad2", corpus_text={"docno": "doc0", "text": "x"})

    # ------------------------------------------------------------------ fit()

    def test_fit(self):
        trainer = self._trainer()
        trainer.fit(_Corpus.triples(), stage2_pairs=None,
                    stage1_kwargs={"total_steps": 4, "batch_size": 8,
                                   "lr_encoder": 5e-3, "lr_centroid": 1e-2, "lambda_mse": 0.2})
        self.assertTrue(trainer.fitted)
        self.assertFalse(trainer.model.training)
        idx = trainer.repconc_index(f"{self.tmp}/idx_fit", corpus_text=_Corpus.doc_texts)
        self.assertEqual(len(idx), NDOCS)
        res = idx.retriever_pq(topk=5)(
            pd.DataFrame({"qid": ["q300"], "query": [_Corpus.query_text(300)],
                          "query_vec": [ToyBiEncoder().encode_queries([_Corpus.query_text(300)])[0]]}))
        self.assertEqual(len(res), 5)

    # -------------------------------------------------------------- checkpoints

    def test_checkpoint_roundtrip(self):
        trainer = self._trainer()
        trainer.train_stage1(_Corpus.triples(), total_steps=10, batch_size=8,
                             lr_encoder=5e-3, lr_centroid=1e-2, lambda_mse=0.2)
        path = f"{self.tmp}/ckpt.pt"
        trainer.save_checkpoint(path)

        t2 = self._trainer()
        t2._warmup()
        step, _ = t2.load_checkpoint(path)
        self.assertEqual(step, 10)
        np.testing.assert_array_equal(
            t2.pq.centroids.detach().cpu().numpy(), trainer.pq.centroids.detach().cpu().numpy())
        np.testing.assert_array_equal(t2.pq.rotation.cpu().numpy(), trainer.pq.rotation.cpu().numpy())
        orig = {name: m.state_dict() for name, m in trainer.model.encoder_modules()}
        for name, m in t2.model.encoder_modules():
            self.assertIn(name, orig, f"encoder module {name!r} missing after load")
            for k, v in m.state_dict().items():
                np.testing.assert_array_equal(v.cpu().numpy(), orig[name][k].cpu().numpy(), err_msg=f"{name}.{k}")

    # ----------------------------------------------------------------- errors

    def test_stage2_unknown_docno(self):
        trainer = self._trainer()
        trainer._warmup()
        with self.assertRaises(ValueError):
            trainer.train_stage2([{"qid": "q", "query": "hello", "doc_id_a": "doc9999"}],
                                 total_steps=1, batch_size=8)


if __name__ == "__main__":
    unittest.main()
