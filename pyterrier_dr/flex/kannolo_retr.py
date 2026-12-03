

import pyterrier as pt
import pandas as pd
import pyterrier_alpha as pta
from pyterrier_dr.flex.core import FlexIndex
from pyterrier_dr.util import assert_kannolo
import numpy as np
import os

class KannoloRetriever(pt.Transformer):
    def __init__(self, flex_index, kindex, docnos, *args, num_results: int = 1000, early_exit_threshold=None, ef_search: int = 100, drop_query_vec: bool = False, num_threads: int = 0, index_spec=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.flex_index = flex_index
        self.kindex = kindex
        self.num_results = num_results
        self.docnos = docnos
        self.early_exit_threshold = early_exit_threshold
        self.ef_search = ef_search
        self.drop_query_vec = drop_query_vec
        self.num_threads = num_threads
        self.index_spec = index_spec

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        pta.validate.query_frame(df, extra_columns=['query_vec'])
        df = df.reset_index(drop=True)
        result = pta.DataFrameBuilder(['docno', 'score', 'rank'])
        if len(df) == 0:
            return result.to_df(df)

        qvecs = np.ascontiguousarray(np.vstack(df['query_vec'].values), dtype=np.float32)
        k = min(self.num_results, len(self.docnos))
        num_q = len(df)
        # with metric="ip", kannolo returns inner products (higher is better), best first;
        # missing results are padded with id -1
        all_scores, all_docids = self.kindex.search(qvecs, k=k, ef_search=self.ef_search, early_exit_threshold=self.early_exit_threshold, num_threads=self.num_threads)
        assert all_scores.shape == (num_q, k), f"Expected scores of shape {(num_q, k)}, but got {all_scores.shape}"

        for i in range(num_q):
            scores = all_scores[i]
            docids = all_docids[i]
            mask = docids != -1
            docids = docids[mask]
            scores = scores[mask]
            result.extend({
                'docno': self.docnos[docids],
                'score': scores,
                'rank': np.arange(docids.shape[0]),
            })

        if self.drop_query_vec:
            df = df.drop(columns='query_vec')
        return result.to_df(df)

    def __eq__(self, other):
        if not isinstance(other, KannoloRetriever):
            return NotImplemented
        return (
            self.flex_index.index_path == other.flex_index.index_path and
            self.index_spec == other.index_spec and
            self.num_results == other.num_results and
            self.early_exit_threshold == other.early_exit_threshold and
            self.ef_search == other.ef_search and
            self.drop_query_vec == other.drop_query_vec and
            self.num_threads == other.num_threads
        )

    def __hash__(self):
        return hash((
            KannoloRetriever,
            self.flex_index.index_path,
            self.index_spec,
            self.num_results,
            self.early_exit_threshold,
            self.ef_search,
            self.drop_query_vec,
            self.num_threads,
        ))

def _kannolo_retr_hsnw(self, m: int = 32, ef_construction: int = 200, ef_search: int = 100, num_results: int = 1000, early_exit_threshold: float = None, drop_query_vec: bool = False, num_threads: int = 0) -> pt.Transformer:
    """Returns a retriever that searchers over a `kannolo` <https://github.com/TusKANNy/kannolo/>_ 
    HSWN index.

    Args:
        m (int): the number of nearest neighbors to consider during construction
        ef_construction (int): the size of the dynamic list used during construction. 
            This determines how many nearest neighbors are evaluated when adding a new 
            vector to the graph, directly controlling the trade-off between indexing speed 
            and recall.
        ef_search (int): the size of the dynamic list used during search.
        num_results (int): the number of results to return per query
        early_exit_threshold (float, optional): if set, the search will stop early
            if the score of the last retrieved document is below this threshold. This
            can be used to speed up search at the cost of potentially missing relevant documents.
        drop_query_vec (bool, optional): whether to drop the query vector from the output
        num_threads (int): number of threads for batch search. 0 (default) uses all available
            cores via rayon's default thread pool; 1 runs serially; n builds a temporary pool
            with n threads.

    .. note::
        This transformer requires the ``kannolo`` package to be installed. Installation instructions are available
        in the `kannolo repository <https://github.com/TusKANNy/kannolo>`__.
        By using this method, you agree to cite the kANNolo paper (ECIR 2025) in any kind of material you produce 
        where it was used to conduct a search or experimentation, whether be it a research paper, dissertation, 
        article, poster, presentation, or documentation. For more on the kANNolo Citation License and the BibTex 
        see https://github.com/TusKANNy/kannolo?tab=readme-ov-file#citation-license

    .. cite.dblp conf/ecir/DelfinoEMNRV25

    """
    assert_kannolo()
    _citation_license()
    import kannolo

    docnos, dvecs, _ = self.payload(return_docnos=True, return_dvecs=True)
    index_name = f'kannolo_hnsw-{m}_ef-{ef_construction}'
    # The .kannolo suffix distinguishes files in the kannolo>=0.18 format from those written by
    # older versions (DensePlainHNSW), which kannolo.load cannot read.
    index_path = os.path.join(str(self.index_path), f'{index_name}.kannolo')
    if index_name not in self._cache:
        if not os.path.exists(index_path):
            kindex = kannolo.build(
                dvecs.view(np.ndarray),
                metric="ip",
                encoder=kannolo.Plain("f16"),
                index=kannolo.HNSW(m=m, ef_construction=ef_construction),
            )
            kindex.save(index_path)
        else:
            kindex = kannolo.load(index_path)
        self._cache[index_name] = kindex
    else:
        kindex = self._cache[index_name]

    return KannoloRetriever(self, kindex, docnos, num_results=num_results, ef_search=ef_search, early_exit_threshold=early_exit_threshold, drop_query_vec=drop_query_vec, num_threads=num_threads, index_spec=('kannolo_hnsw', m, ef_construction))

FlexIndex.kannolo_hnsw_retriever = _kannolo_retr_hsnw

def _citation_license():
    print(
        """
This uses the TusKANNy kannolo library from Pisa, Tuscany, Italy — ISTI-CNR · University of Pisa. 

By using this method, you agree to cite the kANNolo paper (ECIR 2025) in any kind of material you produce 
where it was used to conduct a search or experimentation, whether be it a research paper, dissertation, 
article, poster, presentation, or documentation. For more on the kANNolo Citation License and the BibTex see
https://github.com/TusKANNy/kannolo?tab=readme-ov-file#citation-license
""")
