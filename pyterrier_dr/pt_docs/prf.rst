Dense Pseudo-Relevance Feedback
===============================

.. related:: pyterrier_dr.AveragePrf
.. related:: pyterrier_dr.VectorPrf

Dense Pseudo Relevance Feedback (PRF) is a technique to improve the performance of a retrieval system by expanding the
original query vector with the vectors from the top-ranked documents. The classical idea is that the top-ranked documents 
can help to create a more accurate query formulation. In dense retrieval terms, we take the document vectors of the 
top-ranked documents, and use these for a further round of retrieval. The revised query vectors can also take 
into account the original query vector, to prevent too much "query-drift".

PyTerrier-DR provides two dense PRF implementations: :class:`~pyterrier_dr.AveragePrf` and :class:`~pyterrier_dr.VectorPrf`.

Both accept ``doc_weights`` to weight the top ``k`` document vectors per query:

* ``uniform`` (the default): weight each document by 1.
* ``scores``: use the raw retrieval scores.
* ``softmax``: apply softmax to the scores divided by ``temperature`` (default 1.0).
* ``max``: divide each score by the maximum score.
* ``sum``: divide each score by the sum of the scores.

All modes except ``uniform`` require a finite ``score`` column. The ``max`` and
``sum`` modes require a nonzero denominator. The temperature must be positive
and finite. The weighted document vectors are averaged using the original
number of vectors, rather than dividing by the sum of the weights. In
``AveragePrf`` the original query vector retains weight 1 and is included in
that average; in ``VectorPrf`` it is combined separately using ``alpha`` and
``beta``.
