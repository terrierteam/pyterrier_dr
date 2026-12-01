Joint Product Quantization
=====================================================

Joint Product Quantization (JPQ) first learns product quantization (PQ) 
centroids over document embeddings from an existing index, 
then jointly optimizes these centroids and the query encoder.

Training
-----------------------------------------------------

JPQ training requires:

- A :class:`~pyterrier_dr.BiEncoder` model
- A :class:`~pyterrier_dr.FlexIndex` containing document embeddings produced by the :class:`~pyterrier_dr.BiEncoder`
- A list of training examples, where each item is a ``dict`` containing
    - ``query`` (str): the input query text
    - ``doc_id_a`` (str): document identifier for a relevant (positive) document
    - ``doc_id_b`` (str): document identifier for a non-relevant (negative) document

:class:`pyterrier_dr.jpq.JPQTrainer` implements the training code.
Call :meth:`~pyterrier_dr.jpq.JPQTrainer.fit` to train JPQ. After training, call :meth:`~pyterrier_dr.jpq.JPQTrainer.jpq_index` 
to save the :class:`~pyterrier_dr.jpq.JPQIndex`. See example below:

.. code-block:: python
    :caption: Example for training JPQ with E5

    from pyterrier_dr import FlexIndex, E5
    from pyterrier_dr.jpq import JPQTrainer

    index = FlexIndex("path/to/e5_index")
    model = E5()
    trainer = JPQTrainer(model, index, M=96, nbits=8, pq_impl="faiss2opq")

    training_docpairs = [
        {
            "query": "chemical reactions in water",
            "doc_id_a": "doc_1",
            "doc_id_b": "doc_2",
        },
        # ...
    ]
    save_path = "e5_jpq"
    trainer.fit(training_docpairs=training_docpairs)
    jpq_index = trainer.jpq_index(save_path)
    trainer.query_encoder.model.save_pretrained(save_path)

PQ-only indexing
-----------------------------------------------------

To quantize an existing :class:`~pyterrier_dr.FlexIndex` without training a
query encoder, build a PQ index at a new path:

.. code-block:: python

    from pyterrier_dr import FlexIndex
    from pyterrier_dr.jpq import JPQIndex

    index = FlexIndex("path/to/e5_index")
    pq_index = JPQIndex.build_pq_index(
        index, "e5_pq", M=96, nbits=8, OPQ=True, pq_sample_size=10000
    )

Set ``OPQ=False`` to disable the rotation. By default all document vectors are
used to train the quantizer; a sample size limits training but all documents
are encoded. The sample must contain at least ``2**nbits`` vectors, and OPQ
requires at least 256 vectors. The original query encoder can be used for retrieval.



Retrieval
-----------------------------------------------------

JPQ retrieval requires:

- The fine-tuned query encoder
- The corresponding :class:`~pyterrier_dr.jpq.JPQIndex`

With a :class:`~pyterrier_dr.jpq.JPQIndex`, you can create a PQ retriever by calling
:meth:`~pyterrier_dr.jpq.JPQIndex.retriever_pq`. An example is provided below:

.. code-block:: python
    :caption: Example for retrieval using JPQ (E5)

    from pyterrier_dr import E5
    from pyterrier_dr.jpq import JPQIndex
    from sentence_transformers import SentenceTransformer

    path = "e5_jpq"

    model = E5()
    model.model = SentenceTransformer(path, device="cuda")
    jpq_index = JPQIndex(path)

    pipeline = model.query_encoder() >> jpq_index.retriever_pq()
    results = pipeline.search("chemical reactions in water")

Loading document vectors
-----------------------------------------------------

Call :meth:`~pyterrier_dr.jpq.JPQIndex.vec_loader` to add reconstructed
``doc_vec`` vectors and their PQ ``codes`` to a frame containing ``docno``
or internal ``docid`` values. For OPQ indexes, vectors are returned in the
original query space, so they can be used directly with unrotated query vectors.

.. code-block:: python

    vectors = jpq_index.vec_loader()(results)


API Reference
-----------------------------------------------------

.. autoclass:: pyterrier_dr.jpq.JPQTrainer
    :members: fit, jpq_index

.. autoclass:: pyterrier_dr.jpq.JPQIndex
    :members: docnos, codes, dvecs, opq, vec_loader, retriever_pq, retriever_flat, retriever_prune, build_pq_index, build_zero_shot_index
