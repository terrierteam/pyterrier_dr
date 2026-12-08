from typing import Literal

import numpy as np
import pandas as pd
import pyterrier as pt
import pyterrier_alpha as pta


DocWeights = Literal['uniform', 'scores', 'softmax', 'max', 'sum']


def _validate_doc_weights(doc_weights: DocWeights, temperature: float) -> None:
    if doc_weights not in ('uniform', 'scores', 'softmax', 'max', 'sum'):
        raise ValueError(f'Unknown document weighting: {doc_weights!r}')
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')


def _weighted_doc_vecs(docs: pd.DataFrame, doc_weights: DocWeights, temperature: float) -> np.ndarray:
    doc_vecs = np.stack([row.doc_vec for row in docs.itertuples()])
    if doc_weights == 'uniform':
        return doc_vecs

    scores = docs['score'].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError('Feedback document scores must be finite')
    if doc_weights == 'scores':
        weights = scores
    elif doc_weights == 'softmax':
        weights = np.exp((scores - np.max(scores)) / temperature)
        weights /= np.sum(weights)
    else:
        denominator = np.max(scores) if doc_weights == 'max' else np.sum(scores)
        if not np.isfinite(denominator) or denominator == 0:
            raise ValueError(f'Cannot use {doc_weights!r} weighting with a zero or non-finite denominator')
        weights = scores / denominator
    return doc_vecs * weights.reshape((-1,) + (1,) * (doc_vecs.ndim - 1))


class VectorPrf(pt.Transformer):
    """
    Performs a Rocchio-esque PRF by linearly combining the query_vec column with 
    the doc_vec column of the top k documents.

    Arguments:
     - alpha: weight of original query_vec
     - beta: weight of doc_vec
     - k: number of pseudo-relevant feedback documents
     - doc_weights: weighting of feedback documents (default: ``'uniform'``)
     - temperature: positive softmax temperature (default: 1.0)

    Expected Input Columns: ``['qid', 'query_vec', 'docno', 'doc_vec']``;
    score-based weighting also requires ``score``.

    Output Columns: ``['qid', 'query_vec']`` (Any other query columns from the input are also pulled included in the output.)

    Example::
    
            prf_pipe = model >> index >> index.vec_loader() >> pyterrier_dr.VectorPrf() >> index 

    .. cite.dblp:: journals/tois/0009MZKZ23
    """
    def __init__(self,
        *,
        alpha: float = 1,
        beta: float = 0.2,
        k: int = 3,
        doc_weights: DocWeights = 'uniform',
        temperature: float = 1.0
    ):
        _validate_doc_weights(doc_weights, temperature)
        self.alpha = alpha
        self.beta = beta
        self.k = k
        self.doc_weights = doc_weights
        self.temperature = temperature

    def compile(self) -> pt.Transformer:
        return pt.RankCutoff(self.k) >> self

    @pta.transform.by_query(add_ranks=False)
    def transform(self, inp: pd.DataFrame) -> pd.DataFrame:
        """Performs Vector PRF on the input dataframe."""
        extra_columns = ['query_vec', 'doc_vec']
        if self.doc_weights != 'uniform':
            extra_columns.append('score')
        pta.validate.result_frame(inp, extra_columns=extra_columns)

        query_cols = [col for col in inp.columns if col.startswith('q') and col != 'query_vec']
        if len(inp) == 0:
            return pd.DataFrame([], columns=query_cols + ['query_vec'])

        # get the docvectors for the top k docs
        doc_vecs = _weighted_doc_vecs(inp.head(self.k), self.doc_weights, self.temperature)
        # combine their average and add to the query
        query_vec = self.alpha * inp['query_vec'].iloc[0] + self.beta * np.mean(doc_vecs, axis=0)
        # generate new query dataframe with the existing query columns and the new query_vec
        return pd.DataFrame([[inp[c].iloc[0] for c in query_cols] + [query_vec]], columns=query_cols + ['query_vec'])

    def __repr__(self):
        return f"VectorPrf(alpha={self.alpha}, beta={self.beta}, k={self.k}, doc_weights={self.doc_weights!r}, temperature={self.temperature})"


class AveragePrf(pt.Transformer):
    """
    Performs Average PRF (as described by Li et al.) by averaging the query_vec column with 
    the doc_vec column of the top k documents.

    Arguments:
     - k: number of pseudo-relevant feedback documents
     - doc_weights: weighting of feedback documents (default: ``'uniform'``)
     - temperature: positive softmax temperature (default: 1.0)

    Expected Input Columns: ``['qid', 'query_vec', 'docno', 'doc_vec']``;
    score-based weighting also requires ``score``.

    Output Columns: ``['qid', 'query_vec']`` (Any other query columns from the input are also pulled included in the output.)

    Example::
    
            prf_pipe = model >> index >> index.vec_loader() >> pyterrier_dr.AveragePrf() >> index 

    .. cite.dblp:: journals/tois/0009MZKZ23
    """
    def __init__(self,
        *,
        k: int = 3,
        doc_weights: DocWeights = 'uniform',
        temperature: float = 1.0
    ):
        _validate_doc_weights(doc_weights, temperature)
        self.k = k
        self.doc_weights = doc_weights
        self.temperature = temperature

    def compile(self) -> pt.Transformer:
        return pt.RankCutoff(self.k) >> self
    
    @pta.transform.by_query(add_ranks=False)
    def transform(self, inp: pd.DataFrame) -> pd.DataFrame:
        """Performs Average PRF on the input dataframe."""
        extra_columns = ['query_vec', 'doc_vec']
        if self.doc_weights != 'uniform':
            extra_columns.append('score')
        pta.validate.result_frame(inp, extra_columns=extra_columns)

        query_cols = [col for col in inp.columns if col.startswith('q') and col != 'query_vec']

        if len(inp) == 0:
            return pd.DataFrame([], columns=query_cols + ['query_vec'])

        # get the docvectors for the top k docs and the query_vec
        docs = inp.head(self.k)
        all_vecs = np.expand_dims(inp['query_vec'].iloc[0], axis=0)
        if len(docs):
            doc_vecs = _weighted_doc_vecs(docs, self.doc_weights, self.temperature)
            all_vecs = np.concatenate((all_vecs, doc_vecs))
        # combine their average and add to the query
        query_vec = np.mean(all_vecs, axis=0)
        # generate new query dataframe with the existing query columns and the new query_vec
        return pd.DataFrame([[inp[c].iloc[0] for c in query_cols] + [query_vec]], columns=query_cols + ['query_vec'])

    def __repr__(self):
        return f"AveragePrf(k={self.k}, doc_weights={self.doc_weights!r}, temperature={self.temperature})"
