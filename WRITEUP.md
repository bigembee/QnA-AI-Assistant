# Write-up: Company Policy Q&A Assistant

## Results

On the 15 test questions the assistant gave 10 correct answers, 3 correct refusals and 2 partially correct answers. Every refusal was right: it never refused a question the documents answer, and it never answered one of the three they do not (pensions, dogs, stock options). Every quote it returned appears word for word in the cited section, because the code drops any citation it cannot verify.

Outcomes were first suggested automatically (expected facts as regex patterns, plus the documents each answer must cite) and then checked by reading each answer against the policies. The manual pass changed two outcomes from `correct` to `partially_correct`.

## Where it failed

**Question 7, lost laptop.** The answer gives the right steps (report to IT Support within 24 hours so the device can be locked and wiped), then adds "also file a police report". The policy requires a police report only for theft; the question is about a loss. The theft rule sits in the same section as the reporting rule, and the model applied it to a situation it does not cover.

**Question 10, supplier gift.** The answer opens with "No", then correctly says the gift must be declared to Compliance, who decide whether it may be kept, returned or donated. The verdict contradicts both the policy and the rest of the answer.

Both failures have the same cause: the answer claims more than the source says. My automatic grading could not catch either one, because it checks that the right facts are present, not that nothing wrong has been added. The citation check could not catch them either, because the quotes were genuine; what failed was the reasoning from quote to answer.

**Smaller issues.** Question 12 says the repayment "will be deducted" from the final salary where the policy says "where possible". I kept it as correct but noted it. Answers also vary between runs even at `temperature=0`: question 11 was partially correct in one run and correct in the next, so a single run is not a stable score.

## Problems found during development

- **Wrong section numbers.** In early runs the model often wrote the section heading ("Hybrid working model") in the `section` field instead of the number, so every citation failed verification and correct answers became refusals. Printing the raw model output showed this immediately. I clarified the prompt and changed the code to treat the quote as the evidence: if the named section does not contain the quote, the citation is moved to the retrieved section of the same document that does.
- **Similarity scores cannot decide refusals.** The unanswerable pension question scored 0.681, higher than the answerable lost-laptop question at 0.679. Embedding similarity measures topic, not whether a passage answers the question, so refusal is decided by the model and enforced by citation checks instead of a threshold.
- **Vocabulary mismatch in retrieval.** "Which days am I expected to be in the office?" ranks the right section 6th, because the policy talks about "anchor days". Retrieving 8 chunks covers it, but this is the weakest point of retrieval.

## What I would improve

1. **Check that the answer follows from the quotes.** A second, cheap model call (or a natural language inference model) could check each sentence of the answer against its cited quotes and flag unsupported claims. Both failures above would likely have been caught.
2. **Tighten the prompt for verdicts.** Add a rule not to give a yes/no verdict unless the policy states one, and to apply conditional rules (such as "theft must be reported to the police") only when the question meets the condition.
3. **Hybrid retrieval.** Combine embeddings with keyword search (BM25) so wording differences matter less, and measure the change with the existing recall script.
4. **A bigger, repeated evaluation.** Fifteen questions are few. I would add paraphrases and harder multi-document questions, run each question several times, and report the spread rather than one result.
5. **Index the policy metadata line.** Policy number, version, effective date and owner are currently not searchable.
6. **Production hardening.** Retry Groq rate-limit errors with backoff, return `503` with a retry hint when the provider is overloaded, and bake the embedding model into a container image so the first start does not download it.

## Known limitations

- **External dependency.** Answers depend on Groq's free tier, which limits requests and tokens per minute. Under heavy use the service returns `500` until the limit resets.
- **First start.** The embedding model (about 70 MB) is downloaded on first start; in my clean-install test the service was ready after 86 seconds.
- **What is verified.** Quotes are checked, but the answer text and any calculation in it (such as 50% of NGN 300,000) are not checked by code.
- **Quote checks are per section.** A quote that spans two sections would be rejected even if it is genuine. This is stricter than the contract's check, which is the safe direction.
- **Scope.** English only, the 10 provided documents only, no authentication, and everything is held in memory in a single process. That is fine at this size, but a larger document set would need a persistent vector store and a document update process.
