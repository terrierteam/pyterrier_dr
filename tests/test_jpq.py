import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from pyterrier_dr import FlexIndex
import pyterrier_dr, torch, pyterrier as pt
from pyterrier.measures import *
import torch

class TestJPQ(unittest.TestCase):

    def test_build_pq_index(self):
        import faiss
        from pyterrier_dr.jpq import JPQIndex, JPQTrainer

        rng = np.random.default_rng(42)
        vectors = rng.normal(size=(64, 4)).astype(np.float32)
        docs = [{'docno': f'doc{i}', 'doc_vec': vec} for i, vec in enumerate(vectors)]
        previous_threads = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as destdir:
                source = FlexIndex(str(Path(destdir) / 'source'), verbose=False)
                source.index(docs)
                path = Path(destdir) / 'pq'
                index = JPQIndex.build_pq_index(source, path, M=2, nbits=4, OPQ=False, pq_sample_size=32)
                self.assertEqual(len(index), len(docs))
                self.assertEqual(list(index.docnos.fwd[:]), [d['docno'] for d in docs])
                self.assertEqual(index.codes.shape, (64, 2))
                self.assertEqual(index.dvecs.shape, (2, 16, 2))
                self.assertIsNone(index.opq)
                for m in range(2):
                    expected = (vectors[:, 2*m:2*m+2] @ index.dvecs[m].T).argmax(axis=1)
                    np.testing.assert_array_equal(index.codes[:, m], expected)
                self.assertEqual(len(index.retriever_pq(topk=5)(
                    pd.DataFrame([{'qid': 'q', 'query_vec': vectors[0]}])
                )), 5)

                with patch.object(JPQTrainer, '_compute_PQ', side_effect=AssertionError('unexpected training')):
                    with self.assertRaises(RuntimeError):
                        JPQIndex.build_pq_index(source, path, M=2, nbits=4)
                self.assertEqual(len(JPQIndex(path)), len(docs))
                with self.assertRaises(ValueError):
                    JPQIndex.build_pq_index(source, Path(destdir) / 'bad', M=2, nbits=4, pq_sample_size=0)
                with self.assertRaisesRegex(ValueError, 'backbone_model'):
                    JPQTrainer(None, source, M=2, nbits=4).fit([], pq_only=False)
        finally:
            faiss.omp_set_num_threads(previous_threads)

    def test_build_opq_index(self):
        from pyterrier_dr.jpq import JPQIndex, JPQTrainer

        vectors = np.arange(32, dtype=np.float32).reshape(8, 4)
        docs = [{'docno': f'doc{i}', 'doc_vec': vec} for i, vec in enumerate(vectors)]
        centroids = np.arange(64, dtype=np.float32).reshape(2, 16, 2)
        codes = np.tile(np.array([[1, 2]], dtype=np.uint8), (len(docs), 1))
        rotation = np.eye(4, dtype=np.float32)[::-1].copy()

        def compute_pq(trainer, sample_size, docids, vecs):
            self.assertEqual(trainer.pq_impl, 'faiss2opq')
            self.assertEqual(sample_size, len(docs))
            np.testing.assert_array_equal(docids, np.arange(len(docs)))
            np.testing.assert_array_equal(vecs, vectors)
            return codes, centroids, SimpleNamespace(centroids=centroids, opq=rotation)

        with tempfile.TemporaryDirectory() as destdir:
            source = FlexIndex(str(Path(destdir) / 'source'), verbose=False)
            source.index(docs)
            with patch.object(JPQTrainer, '_compute_PQ', autospec=True, side_effect=compute_pq):
                index = JPQIndex.build_pq_index(source, Path(destdir) / 'opq', M=2, nbits=4)
            np.testing.assert_array_equal(index.codes, codes)
            np.testing.assert_array_equal(index.dvecs, centroids)
            np.testing.assert_array_equal(index.opq, rotation)
            self.assertEqual(list(index.docnos.fwd[:]), [d['docno'] for d in docs])

    def test_build_opq_index_end_to_end(self):
        import faiss
        from pyterrier_dr.jpq import JPQIndex

        rng = np.random.default_rng(42)
        vectors = rng.normal(size=(300, 4)).astype(np.float32)
        docs = [{'docno': f'doc{i}', 'doc_vec': vec} for i, vec in enumerate(vectors)]
        previous_threads = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as destdir:
                source = FlexIndex(str(Path(destdir) / 'source'), verbose=False)
                source.index(docs)
                path = Path(destdir) / 'opq'
                with patch('pyterrier_dr.jpq.train.autodevice', return_value=torch.device('cpu')):
                    JPQIndex.build_pq_index(source, path, M=2, nbits=4)

                index = JPQIndex(path)
                self.assertEqual(len(index), len(docs))
                self.assertEqual(list(index.docnos.fwd[:]), [d['docno'] for d in docs])
                self.assertEqual(index.codes.shape, (len(docs), 2))
                self.assertEqual(index.dvecs.shape, (2, 16, 2))
                self.assertIsNotNone(index.opq)
                np.testing.assert_allclose(index.opq.T @ index.opq, np.eye(4), atol=1e-5)
                rotated = vectors @ index.opq
                for m in range(2):
                    expected = (rotated[:, 2*m:2*m+2] @ index.dvecs[m].T).argmax(axis=1)
                    np.testing.assert_array_equal(index.codes[:, m], expected)

                reconstructed = index.dvecs[np.arange(2), index.codes].reshape(len(docs), 4) @ index.opq.T
                loaded = index.vec_loader()(pd.DataFrame({'docid': [0, 3]}))
                np.testing.assert_allclose(np.stack(loaded['doc_vec']), reconstructed[[0, 3]], atol=1e-5)
                results = index.retriever_pq(topk=5)(
                    pd.DataFrame([{'qid': 'q', 'query_vec': vectors[0]}])
                )
                self.assertEqual(len(results), 5)
                expected_scores = reconstructed @ vectors[0]
                np.testing.assert_allclose(
                    results['score'].to_numpy(),
                    expected_scores[results['docid'].to_numpy()],
                    rtol=1e-5, atol=1e-5,
                )
                self.assertAlmostEqual(results.iloc[0]['score'], expected_scores.max(), places=5)
        finally:
            faiss.omp_set_num_threads(previous_threads)

    def test_vec_loader(self):
        from pyterrier_dr.jpq import JPQIndex

        centroids = np.array([
            [[1, 2], [3, 4], [5, 6], [7, 8]],
            [[10, 20], [30, 40], [50, 60], [70, 80]],
        ], dtype=np.float32)
        codes = np.array([[0, 3], [2, 1], [1, 0]], dtype=np.uint8)
        rotation = np.array([
            [0, -1, 0, 0], [1, 0, 0, 0],
            [0, 0, 0, -1], [0, 0, 1, 0],
        ], dtype=np.float32)
        reconstructed = np.array([[1, 2, 70, 80], [5, 6, 30, 40], [3, 4, 10, 20]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as destdir:
            for opq in (None, rotation):
                with self.subTest(opq=opq is not None):
                    path = destdir + ('/opq' if opq is not None else '/pq')
                    index = JPQIndex.build(path, ['a', 'b', 'c'], codes, centroids, opq=opq)
                    loader = index.vec_loader()
                    expected = reconstructed if opq is None else reconstructed @ opq.T

                    for column, values in [('docid', [2, 0, 2]), ('docno', ['c', 'a', 'c'])]:
                        inp = pd.DataFrame({column: values, 'score': [0.1, 0.2, 0.3]}, index=[4, 1, 4])
                        result = loader(inp)
                        self.assertEqual(result.index.tolist(), [4, 1, 4])
                        self.assertEqual(result['score'].tolist(), [0.1, 0.2, 0.3])
                        np.testing.assert_array_equal(np.stack(result['codes']), codes[[2, 0, 2]])
                        np.testing.assert_array_equal(np.stack(result['doc_vec']), expected[[2, 0, 2]])

                    result = loader(pd.DataFrame({'docid': [1], 'docno': ['a']}))
                    np.testing.assert_array_equal(result.iloc[0]['codes'], codes[1])
                    for column in ('docid', 'docno'):
                        inp = pd.DataFrame({column: pd.Series(dtype=object), 'score': pd.Series(dtype=float)})
                        empty = loader(inp)
                        pt.validate.columns(empty, includes=[column, 'score', 'doc_vec', 'codes'])
                        self.assertEqual(list(empty.columns), [column, 'score', 'doc_vec', 'codes'])
                        pd.testing.assert_frame_equal(empty[[column, 'score']], inp)
                        self.assertTrue(empty.empty)
                    with self.assertRaises(pt.validate.InputValidationError):
                        loader(pd.DataFrame({'score': [1]}))
                    with self.assertRaises(pt.validate.InputValidationError):
                        loader(pd.DataFrame({'score': pd.Series(dtype=float)}))
                    self.assertEqual(loader, JPQIndex(path).vec_loader())
                    self.assertEqual(hash(loader), hash(JPQIndex(path).vec_loader()))

            empty_index = JPQIndex.build(
                destdir + '/empty', [], np.empty((0, 2), dtype=np.uint8), centroids, opq=None,
            )
            for column in ('docid', 'docno'):
                empty = empty_index.vec_loader()(pd.DataFrame({column: pd.Series(dtype=object)}))
                pt.validate.columns(empty, includes=[column, 'doc_vec', 'codes'])
                self.assertTrue(empty.empty)

    @unittest.skipIf(not torch.cuda.is_available(), "No CUDA")
    def test_jpq(self):
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        print(f"Using device: {device}")

        tct = pyterrier_dr.TctColBert(device=device)#device=torch.device("mps"))
        index = FlexIndex("./tests/fixtures/vaswani_tct.flex")
        from pyterrier_dr.jpq import JPQTrainer
        #t = JPQTrainer(tct, index, pq_impl='sklearn', M=4, nbits=4)
        t = JPQTrainer(tct, index, pq_impl='faiss2opq', M=96, nbits=7)
        
        dataset = pt.get_dataset("vaswani")
        doc_pairs = pyterrier_dr.jpq.utils.queries_qrels_to_pairsiter(
            dataset.get_topics(), 
            # vaswani has no negative judgements in qrels, add a random doc from corpus as negative for each query
            pyterrier_dr.jpq.utils.sample_random_negatives( 
                dataset.get_qrels(), 
                1, 
                index.payload(return_dvecs=False)[0].fwd),
            max_neg=1
            )
        
        doc_pairs = list(doc_pairs)[:256] # limit for test speed
        t.fit(
            doc_pairs, 
            total_steps=1_000_000, 
            patience=2, 
            pq_sample_size=10000, 
            eval_queries=dataset.get_topics(), 
            eval_qrels= dataset.get_qrels(), 
            valid_every=64,
            jpq_negs = 10,
            lambda_rank=True,
            in_batch=True
        )
        from tempfile import mkdtemp
        import os, shutil
        dest = mkdtemp()
        os.rmdir(dest)
        jpqindex = t.jpq_index(dest)
        oldmodel = pyterrier_dr.TctColBert()

        p = [
            (tct >> jpqindex.retriever_flat()),
            (tct >> jpqindex.retriever_prune()),
            (tct >> jpqindex.retriever_pq())
        ]
        for r in p:
            res = r.search("chemical reactions")
            print(res.head())
            print(len(res))
        print(pt.Experiment(
            [oldmodel >> index] + p,
            dataset.get_topics(),
            dataset.get_qrels(),
            eval_metrics=[RR@100, MAP, nDCG@10, "mrt"],
            names=["baseline", "JPQ flat", "JPQ prune", "JPQ PQ"]
        ))
        del(jpqindex)
        shutil.rmtree(dest)
