import unittest
import numpy as np
import pandas as pd
import pyterrier as pt
from pyterrier_dr import AveragePrf, VectorPrf


class TestModels(unittest.TestCase):

    def test_document_weights(self):
        inp = pd.DataFrame([
            ['q1', np.array([3., 6.]), 'd1', np.array([2., 0.]), 2.],
            ['q1', np.array([3., 6.]), 'd2', np.array([0., 4.]), 1.],
            ['q1', np.array([3., 6.]), 'd3', np.array([100., 100.]), 100.],
            ['q2', np.array([1., 2.]), 'd4', np.array([4., 8.]), 3.],
        ], columns=['qid', 'query_vec', 'docno', 'doc_vec', 'score'])
        softmax_first = np.exp(0.5) / (np.exp(0.5) + 1)
        weights = {
            'uniform': (1., 1., 1.),
            'scores': (2., 1., 3.),
            'max': (1., 0.5, 1.),
            'sum': (2 / 3, 1 / 3, 1.),
            'softmax': (softmax_first, 1 - softmax_first, 1.),
        }
        for cls in (VectorPrf, AveragePrf):
            for mode, (w1, w2, w3) in weights.items():
                with self.subTest(cls=cls.__name__, mode=mode):
                    prf = cls(k=2, doc_weights=mode, temperature=2.)
                    out = prf(inp).set_index('qid')
                    q1_docs = np.array([2 * w1, 4 * w2])
                    q2_docs = np.array([4 * w3, 8 * w3])
                    if cls is VectorPrf:
                        expected_q1 = np.array([3., 6.]) + 0.2 * q1_docs / 2
                        expected_q2 = np.array([1., 2.]) + 0.2 * q2_docs
                    else:
                        expected_q1 = (np.array([3., 6.]) + q1_docs) / 3
                        expected_q2 = (np.array([1., 2.]) + q2_docs) / 2
                    np.testing.assert_allclose(out.loc['q1', 'query_vec'], expected_q1)
                    np.testing.assert_allclose(out.loc['q2', 'query_vec'], expected_q2)

    def test_document_weight_errors(self):
        inp = pd.DataFrame([
            ['q1', np.array([1., 2.]), 'd1', np.array([2., 3.]), 1.],
            ['q1', np.array([1., 2.]), 'd2', np.array([3., 4.]), -1.],
        ], columns=['qid', 'query_vec', 'docno', 'doc_vec', 'score'])
        for cls in (VectorPrf, AveragePrf):
            with self.subTest(cls=cls.__name__, error='unknown mode'):
                with self.assertRaises(ValueError):
                    cls(doc_weights='unknown')
                with self.assertRaises(ValueError):
                    cls(doc_weights='direct')
            for temperature in (0., -1., np.inf, np.nan):
                with self.subTest(cls=cls.__name__, temperature=temperature):
                    with self.assertRaises(ValueError):
                        cls(doc_weights='softmax', temperature=temperature)
            with self.subTest(cls=cls.__name__, error='zero sum'):
                with self.assertRaises(Exception) as caught:
                    cls(doc_weights='sum')(inp)
                self.assertIsInstance(caught.exception.__cause__, ValueError)
                self.assertIn('denominator', str(caught.exception.__cause__))
            with self.subTest(cls=cls.__name__, error='zero max'):
                with self.assertRaises(Exception) as caught:
                    cls(doc_weights='max')(inp.assign(score=[0., -1.]))
                self.assertIsInstance(caught.exception.__cause__, ValueError)
                self.assertIn('denominator', str(caught.exception.__cause__))
            with self.subTest(cls=cls.__name__, error='non-finite scores'):
                with self.assertRaises(Exception) as caught:
                    cls(doc_weights='scores')(inp.assign(score=[np.nan, 1.]))
                self.assertIsInstance(caught.exception.__cause__, ValueError)
                self.assertIn('finite', str(caught.exception.__cause__))
            with self.subTest(cls=cls.__name__, error='missing score'):
                with self.assertRaises(Exception) as caught:
                    cls(doc_weights='scores')(inp.drop(columns='score'))
                self.assertIsInstance(caught.exception.__cause__, pt.validate.InputValidationError)

    def test_softmax_large_scores(self):
        inp = pd.DataFrame([
            ['q1', np.array([0., 0.]), 'd1', np.array([1., 0.]), 1001.],
            ['q1', np.array([0., 0.]), 'd2', np.array([0., 1.]), 1000.],
        ], columns=['qid', 'query_vec', 'docno', 'doc_vec', 'score'])
        expected = np.array([np.e / (np.e + 1), 1 / (np.e + 1)])
        np.testing.assert_allclose(VectorPrf(beta=1., doc_weights='softmax')(inp)['query_vec'].iloc[0], expected / 2)
        np.testing.assert_allclose(AveragePrf(doc_weights='softmax')(inp)['query_vec'].iloc[0], expected / 3)

    def test_average_prf_no_feedback_documents(self):
        inp = pd.DataFrame([
            ['q1', np.array([1., 2.]), 'd1', np.array([3., 4.]), 1.],
        ], columns=['qid', 'query_vec', 'docno', 'doc_vec', 'score'])
        for mode in ('uniform', 'scores', 'softmax', 'max', 'sum'):
            with self.subTest(mode=mode):
                out = AveragePrf(k=0, doc_weights=mode)(inp)
                np.testing.assert_array_equal(out['query_vec'].iloc[0], np.array([1., 2.]))

    def test_average_prf(self):
        prf = AveragePrf()
        with self.subTest('single row'):
            inp = pd.DataFrame([['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([4, 5, 6])]], columns=['qid', 'query', 'query_vec', 'docno', 'doc_vec'])
            out = prf(inp)
            self.assertEqual(out.columns.tolist(), ['qid', 'query', 'query_vec'])
            self.assertEqual(len(out), 1)
            self.assertEqual(out['qid'].iloc[0], 'q1')
            self.assertEqual(out['query'].iloc[0], 'query')
            np.testing.assert_array_equal(out['query_vec'].iloc[0], np.array([2.5, 3.5, 4.5]))

        with self.subTest('multiple rows'):
            inp = pd.DataFrame([
                ['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([4, 5, 6])],
                ['q1', 'query', np.array([1, 2, 3]), 'd2', np.array([1, 4, 2])],
                ['q1', 'query', np.array([1, 2, 3]), 'd3', np.array([8, 7, 1])],
            ], columns=['qid', 'query', 'query_vec', 'docno', 'doc_vec'])
            out = prf(inp)
            self.assertEqual(out.columns.tolist(), ['qid', 'query', 'query_vec'])
            self.assertEqual(len(out), 1)
            np.testing.assert_array_equal(out['query_vec'].iloc[0], np.array([3.5, 4.5, 3.]))

        with self.subTest('multiple rows -- k=3'):
            inp = pd.DataFrame([
                ['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([4, 5, 6])],
                ['q1', 'query', np.array([1, 2, 3]), 'd2', np.array([1, 4, 2])],
                ['q1', 'query', np.array([1, 2, 3]), 'd3', np.array([8, 7, 1])],
                ['q1', 'query', np.array([1, 2, 3]), 'd4', np.array([100, 100, 100])],
            ], columns=['qid', 'query', 'query_vec', 'docno', 'doc_vec'])
            out = prf(inp)
            self.assertEqual(out.columns.tolist(), ['qid', 'query', 'query_vec'])
            self.assertEqual(len(out), 1)
            np.testing.assert_array_equal(out['query_vec'].iloc[0], np.array([3.5, 4.5, 3.]))

        with self.subTest('multiple rows -- k=1'):
            prf.k = 1
            inp = pd.DataFrame([
                ['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([4, 5, 6])],
                ['q1', 'query', np.array([1, 2, 3]), 'd2', np.array([1, 4, 2])],
                ['q1', 'query', np.array([1, 2, 3]), 'd3', np.array([8, 7, 1])],
                ['q1', 'query', np.array([1, 2, 3]), 'd4', np.array([100, 100, 100])],
            ], columns=['qid', 'query', 'query_vec', 'docno', 'doc_vec'])
            out = prf(inp)
            self.assertEqual(out.columns.tolist(), ['qid', 'query', 'query_vec'])
            self.assertEqual(len(out), 1)
            np.testing.assert_array_equal(out['query_vec'].iloc[0], np.array([2.5, 3.5, 4.5]))

        with self.subTest('multiple queries'):
            prf.k = 3
            inp = pd.DataFrame([
                ['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([4, 5, 6])],
                ['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([1, 4, 2])],
                ['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([8, 7, 1])],
                ['q2', 'query2', np.array([4, 6, 1]), 'd1', np.array([9, 4, 2])],
            ], columns=['qid', 'query', 'query_vec', 'docno', 'doc_vec'])
            out = prf(inp)
            self.assertEqual(out.columns.tolist(), ['qid', 'query', 'query_vec'])
            self.assertEqual(len(out), 2)
            self.assertEqual(out['qid'].iloc[0], 'q1')
            np.testing.assert_array_equal(out['query_vec'].iloc[0], np.array([3.5, 4.5, 3.]))
            self.assertEqual(out['qid'].iloc[1], 'q2')
            np.testing.assert_array_equal(out['query_vec'].iloc[1], np.array([6.5, 5., 1.5]))

    def test_vector_prf(self):
        prf = VectorPrf(alpha=0.5, beta=0.5)
        with self.subTest('single row'):
            inp = pd.DataFrame([['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([4, 5, 6])]], columns=['qid', 'query', 'query_vec', 'docno', 'doc_vec'])
            out = prf(inp)
            self.assertEqual(out.columns.tolist(), ['qid', 'query', 'query_vec'])
            self.assertEqual(len(out), 1)
            self.assertEqual(out['qid'].iloc[0], 'q1')
            self.assertEqual(out['query'].iloc[0], 'query')
            np.testing.assert_array_equal(out['query_vec'].iloc[0], np.array([2.5, 3.5, 4.5]))

        with self.subTest('multiple rows'):
            inp = pd.DataFrame([
                ['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([4, 5, 6])],
                ['q1', 'query', np.array([1, 2, 3]), 'd2', np.array([1, 4, 2])],
                ['q1', 'query', np.array([1, 2, 3]), 'd3', np.array([8, 7, 1])],
            ], columns=['qid', 'query', 'query_vec', 'docno', 'doc_vec'])
            out = prf(inp)
            self.assertEqual(out.columns.tolist(), ['qid', 'query', 'query_vec'])
            self.assertEqual(len(out), 1)
            np.testing.assert_almost_equal(out['query_vec'].iloc[0], np.array([2.666667, 3.666667, 3.]), decimal=5)

        with self.subTest('multiple rows -- k=3'):
            inp = pd.DataFrame([
                ['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([4, 5, 6])],
                ['q1', 'query', np.array([1, 2, 3]), 'd2', np.array([1, 4, 2])],
                ['q1', 'query', np.array([1, 2, 3]), 'd3', np.array([8, 7, 1])],
                ['q1', 'query', np.array([1, 2, 3]), 'd4', np.array([100, 100, 100])],
            ], columns=['qid', 'query', 'query_vec', 'docno', 'doc_vec'])
            out = prf(inp)
            self.assertEqual(out.columns.tolist(), ['qid', 'query', 'query_vec'])
            self.assertEqual(len(out), 1)
            np.testing.assert_almost_equal(out['query_vec'].iloc[0], np.array([2.666667, 3.666667, 3.]), decimal=5)

        with self.subTest('multiple rows -- k=1'):
            prf.k = 1
            inp = pd.DataFrame([
                ['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([4, 5, 6])],
                ['q1', 'query', np.array([1, 2, 3]), 'd2', np.array([1, 4, 2])],
                ['q1', 'query', np.array([1, 2, 3]), 'd3', np.array([8, 7, 1])],
                ['q1', 'query', np.array([1, 2, 3]), 'd4', np.array([100, 100, 100])],
            ], columns=['qid', 'query', 'query_vec', 'docno', 'doc_vec'])
            out = prf(inp)
            self.assertEqual(out.columns.tolist(), ['qid', 'query', 'query_vec'])
            self.assertEqual(len(out), 1)
            np.testing.assert_array_equal(out['query_vec'].iloc[0], np.array([2.5, 3.5, 4.5]))

        with self.subTest('multiple queries'):
            prf.k = 3
            inp = pd.DataFrame([
                ['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([4, 5, 6])],
                ['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([1, 4, 2])],
                ['q1', 'query', np.array([1, 2, 3]), 'd1', np.array([8, 7, 1])],
                ['q2', 'query2', np.array([4, 6, 1]), 'd1', np.array([9, 4, 2])],
            ], columns=['qid', 'query', 'query_vec', 'docno', 'doc_vec'])
            out = prf(inp)
            self.assertEqual(out.columns.tolist(), ['qid', 'query', 'query_vec'])
            self.assertEqual(len(out), 2)
            self.assertEqual(out['qid'].iloc[0], 'q1')
            np.testing.assert_almost_equal(out['query_vec'].iloc[0], np.array([2.666667, 3.666667, 3.]), decimal=5)
            self.assertEqual(out['qid'].iloc[1], 'q2')
            np.testing.assert_array_equal(out['query_vec'].iloc[1], np.array([6.5, 5., 1.5]))



if __name__ == '__main__':
    unittest.main()
