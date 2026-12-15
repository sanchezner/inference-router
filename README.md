# inference router

This router sits between clients and any number of [inference engine](https://github.com/sanchezner/inference-engine) workers and decides which worker gets which request. A single engine process can only hold so many requests at once.

The engine is a library, so the HTTP stuff is here. A client sends a completion and reads tokens back as they're produced. This router picks a worker and copies that stream through. The model and tokenizer stay in the worker and the requests arrive as text.

Go takes care of the concurrent streams. A worker is either an engine process or a mock (that speaks the same contract), so the routing can be tested with more workers than my lonely GPU can hold.

Because so many requests start with the same text, a worker that already has that prefix in its KV cache can skip recomputation and the first token comes back quicker (s/o the engine's paged cache). This router is what uses that saving across workers.

As of right now, every policy is checked against a naive baseline, and the mock is checked against the real engine.
