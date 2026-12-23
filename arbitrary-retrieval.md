## Arbitrary Retrieval

### Background

Suppose we want to use pretrained language models for the purpose of retrieving some target passage given a query. In the general case this is a form of search: given a query, what segment of text contains information on that query? There are many approaches to this problem but most center around a relatively simple approach: take a pretrained language model and train it so that embeddings (hidden layer activations) from target inputs minimize some metric (usually $\cos \phi$) with embeddings of correct query inputs from this model, whereas non-target input embeddings maximize the same metric. Essentially models are trained to be able to distinguish between all pairs of non-matching queries and targets, but not to distinguish between pairs of matching queries and targets. 

For certain kinds of retrieval, the aforementioned approach is very effective. One example is the following: given a summary of a text segment, retrieve the matching segment (we will see why current approaches excel at this kind of retrieval later). This can be done to very high precision: given limited compute (4 V100s for around a day) one can pretrain a model from scratch, train it for summary/text retrieval, and end up with a model that is capable of finding the correct text out of 8192 samples, or in other words exhibit a top-1 accuracy, of 71% (see [here](https://arxiv.org/abs/2409.01482v3)). 

On the other hand, there is a growing awareness that this approach is woefully inadequate for other retrieval tasks, many of which are useful. One that is particularly germane here is what one could think of as 'lookup', where a user wants to search a set of text segments for a particular phrase. The sort of retrieval approach mentioned above is generally poor at this task, and is bad enough that production retrieval systems (usually paired with a generative model, ie RAG) usually add a classical search algorithm such as BM25 to make up for these deficiencies. 

On this page, we will explore why this approach fails for lookup-style questions before going on to provide theory as to why this approach will never be able to address this task, provide a new approach that does not suffer this deficiency and finally show empirically how this approach works.

### Training for arbitrary retrieval

When designing an experimental task to capture the essence of being able to retrieve anything, rather than just a typified input such as a summary, we reason as follows: for an embedding to be capable of accurately retrieving *any* input information, the embedding must retain *all* input information as which information to retain is in general not known. This is markedly different from a summary retrieval, where a model must simply judge whether or not a give piece of information is important enough to retain in its embedding.

### Lossless Embeddings via high-fidelity compressions

Given that arbitrary retrieval from an embedding requires that embedding to contain all input token information, how feasible is this for language inputs? Somewhat surprisingly, very feasible: as shown [here](https://arxiv.org/abs/2602.13466), it is not difficult to train an autoencoder to store all input information from a few hundred tokens of diverse corpora (say the FineWeb or another common crawl refinement) in a single embedding. This being the case, we can simply train this type of autoencoder, discard the decoder, and use the embedding produced as the high-fidelity compression for subsequent retrieval training. 

### InfoNCE retrieval training leads to reduced input information retention

Previously it was [observed](https://arxiv.org/abs/2602.13466) that retrieval models trained to match summaries to text segments via InfoNCE do not retain most input information in their embeddings. This is true even when one pretrains a high-fidelity autoencoder (which does retain most input information) and subsequently continues training for retrieval via modification of the encoder using InfoNCE as the objective, which implies that the retrieval training process actively removes encoder information. The question to address is why this occurs: does this information reduction occur because summary-to-story retrieval does not require high-fidelity compression in general, or does it occur because the InfoNCE-based retrieval training method is itself incapable of yielding an encoder capable of high information retention?

This question can be addressed by modifying the retrieval task to one that should in theory require the encoder to maintain all input information (ie retrieve any information), and subsequently training models using the same optimization approach. But does one test whether a model can retrieve any information from an input? We use arbitrary lookup fr this, and in particular the task is to match any phrase taken from an input to that input, given many potential matches. In other words, we form an n-gram of an input as the query and retrieve against complete inputs, all but one of which will not contain this n-gram. Given a single n-gram, as the number of possible target sequences increases the likelihood of being able to find the correct target decreases if each target embedding does not include all token information from that target. This is markedly different from summary-based retrieval, where if the embedding is capable of representing the summary then no other information is required.

Somewhat arbitrarily, we retrieve on 7-grams over target sequences with $n_{ctx}=256$ context. Surprisingly, taking the high-fidelity autoencoder encoder and continuing training for n-gram retrieval via InfoNCE results in a similar embedding information reduction as to what was seen for summary retrieval, even though n-gram lookup should in principle *not* be benefited by embedding information reduction. The following input information measurements are made for InfoNCE-based 7-gram retrieval on 32 targets:

| Pretraining Objective | Post-InfoNCE Input CEL | Pre-InfoNCE Input CEL |
| :--- | :---: | :---: |
| Autoencoding | 5.277 | 0.09 (95.4% accuracy) |
| Next Token Prediction | 5.972 | 6.214 (5.01% accuracy) |

Close examination here shows that for the same causal-trained transformer, n-gram retrieval does results in higher information density in the embedding than summary retrieval (5.972 versus 6.380 input token CEL), which is to be expected given our assumptions stated above. Likewise, training and autoencoder for n-gram retrieval results in high information retention than training a causal model, suggesting that the extra information retention is useful in some way. But if this is the case, why is there such a drastic drop in information retention upon InfoNCE training?

### Why InfoNCE reduces information

It may be wondered whether the source of this decrease in embedding information upon retrieval training is the training setting or whether InfoNCE minimization itself is to blame. As we have made some effort to ensure that the retrieval setting requires lossless compression, we can guess that it is the objective itself that causes this change. And a little theory is enough to convince one that this is indeed the case.

### Retrieval without Information Loss

Perhaps the most straightforward way to prevent information loss is to dispense with model-free retrieval and use a trainable model to match query and target embeddings. To see why this is the case, consider a very general model-free retrieval training setting: one has a set of query and target embeddings and wants to use some operation to measure the similarity between pairs of queries and targets. Minimization of the cosine distance between these pairs is commonly accomplished via InfoNCE, but however it is done the resulting vectors of query and target are ideally indistinguishable by some metric (cosine distance, normed distance, or another metric). The problem is that even if we do not minimize InfoNCE, this setting itself implies a symmetric maximization as Banach (generalized vector) space metrics are by definition symmetric.

Replacing metric minimization with a trainable model allows us to bypass this difficulty of symmetric information entirely. Perhaps simplest way to maintain a high-fidelity encoder's input information during the retrieval training process is to simply freeze the encoder and train only the retrieval model, where the retrieval model is fed a sequence of $n_{ctx}$ embeddings of dimension $d_m$ and maps these to a probability distribution over all target embeddings (for single-query retrieval, $n_{ctx}-1$ of them). This approach was introduced [here](https://arxiv.org/abs/2409.01482), although for summary/story query/target matching was found to be less efficient that standard InfoNCE (which is unsurprising given the findings on this page).

The first test to perform is to 

### Image-Language Modeling

The use of InfoNCE to align embeddings extends beyond retrieval, with this approach forming the basis for most image-language modeling as it is the method CLIP and similar objectives match text and images. But this presents a significant problem: assuming that one has trained an image-language model via CLIP (minimizing InfoNCE) and can generate images by feeding a model text (or vice versa), in the model's view the text you give the model and the resulting image are identical in information content. 

