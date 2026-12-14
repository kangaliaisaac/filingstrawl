# What made retrieval better in `filingstrawl`, and by how much

I built `filingstrawl` to answer questions about SEC filings with passages I can check: every result names the filing, the section and the character span. This note is about the part that took the work, retrieval, and about what I measured when I changed it. The README says how to use the tool; this says why it is built the way it is.

## The hard part

A filing is not a clean document. A 10-K is a long HTML file with a table of contents that repeats every heading, tables laid out as markup, and pages of language that is the same from one year to the next and from one company to the next. Three things follow from that.

- A citation has to point at the same words every time. So each document becomes one canonical text string and every span refers to that string; the text is cut into sections and chunks from it, and the same bytes always give the same text.
- A heading found in the contents list is not the section. A run of headings with only page numbers between them is a contents list and is not treated as a set of sections.
- Boilerplate fills the top of a ranking. A question about a risk factor can return the same paragraph from three years of filings and leave no room for the answer.

I wrote the question set before the first ranker: 60 questions written from 42 real filings, each labelled with the quotes from the filing that answer it. 40 questions are for tuning (`dev`) and 20 were held out (`test`) and never used to choose anything. Four questions have no answer in the corpus and test the agent, so retrieval is scored on the other 56: 37 in `dev` and 19 in `test`. The scores below hold for those 42 filings only.

## What I measured

Recall@k is the share of a question's evidence quotes found in the top k passages, averaged over questions. Precision@5 is the share of the top 5 passages that hold evidence. MRR is the mean of 1 over the rank of the first passage that does. The duplicate rate is the share of the top 10 that repeat another passage in it.

The first ranker is BM25, a keyword ranking. The second adds embeddings (Voyage `voyage-4`) and joins the two rankings by reciprocal rank fusion. Each is scored with near-duplicates left in and collapsed. All four configurations run offline on a frozen snapshot, and `evals/scores.json` holds the numbers. The table below is that file, and a test fails when the two differ.

<!-- eval-numbers -->
| configuration | dev recall@5 | dev recall@10 | dev precision@5 | dev MRR | test recall@10 | test precision@5 | dev duplicate rate@10 |
|---|---|---|---|---|---|---|---|
| bm25 | 0.649 | 0.676 | 0.135 | 0.456 | 0.789 | 0.095 | 0.027 |
| fused | 0.730 | 0.811 | 0.151 | 0.558 | 0.947 | 0.147 | 0.027 |
| bm25_collapsed | 0.649 | 0.676 | 0.130 | 0.458 | 0.789 | 0.095 | 0.000 |
| fused_collapsed | 0.730 | 0.811 | 0.146 | 0.558 | 0.947 | 0.147 | 0.000 |
<!-- end eval-numbers -->

## What made it better

**Embeddings did.** On `dev`, adding them to BM25 took recall@10 from 0.676 to 0.811, recall@5 from 0.649 to 0.730 and MRR from 0.456 to 0.558. On the held-out `test` questions recall@10 went from 0.789 to 0.947 and precision@5 from 0.095 to 0.147. The direction is the same on both splits, which is the reason I trust it more than either number.

The gain is not even. Questions whose answer sits in a particular section ("What does Boeing's cybersecurity strategy prioritize?") were the worst case for keywords: `dev` recall@10 was 0.000 with BM25 alone and 0.600 with embeddings (5 questions, so 3 of them), and `test` went from 0.667 to 1.000 (3 questions, so one). I have not looked at what BM25 ranked for them, so I do not know why they were hard. Figure questions went from 0.714 to 0.857 recall@10 on `dev` (7 questions). Categories where BM25 was already strong (amendments, material events, late notices) stayed at 1.000 recall@10 on `dev`.

**Collapsing duplicates did less, and it is the right trade.** It brings the duplicate rate in the top 10 from 0.027 to 0.000 on `dev`, and leaves recall@5 and recall@10 where they were (0.730 and 0.811). With embeddings fused, it does not raise any score. Precision@5 goes down a little, from 0.151 to 0.146. I read that as the cost of the collapse itself: two copies of a passage that holds the evidence counted as two hits before and count as one now, and precision@5 divides by 5. MRR is unchanged at 0.558. What it buys is a result list in which each passage appears once, with the other filings it appears in listed beside it, and that is what a reader needs from boilerplate. I expected it to matter more on a question that lands on a risk factor repeated across many filings, but this eval does not show that: for the 3 repeated-boilerplate questions on `dev`, collapsing left recall@10 at 0.333 and lowered precision@5 from 0.133 to 0.067.

## What I would not claim

- The question set is 56 scored questions over 42 filings. On `test`, each question is 1 in 19 of the recall, so the `test` numbers move in steps of about five points: the gain from 0.789 to 0.947 is 3 questions, and I trust it only because `dev` moves the same way.
- Boilerplate questions are the weak spot: `dev` recall@10 for "repeated boilerplate" (3 questions) is 0.333 in every configuration, while the 2 on `test` are at 1.000. Embeddings did not help there, and I do not know yet whether the labels, the chunking or the ranking is the cause.
- Citation correctness is 1.000 in every configuration, but it checks that the span of a hit holds the text it claims to hold. It does not check that the hit answers the question.
- The `ask` agent is tested with a scripted model. The scores above are about retrieval, not about the quality of written answers.

## What is next

`filingstrawl serve` already exposes search, passage lookup and the filing list to other programs as read-only MCP tools, but only as a resource server: it checks bearer tokens from an authorization server you run, issues none, and has no request rate limit beyond a cap on paid query embeddings (60 a minute by default). Deploying it is next, then more filing types than the v0.1 minimum, and a look at why repeated-boilerplate questions stay low.
