# refforward

A pure-Go, float64 reference forward for transformer checkpoints, used as an independent parity
oracle by [goinfer](https://github.com/townsendmerino/goinfer) and
[aikit](https://github.com/townsendmerino/aikit).

It reads Hugging Face safetensors with its own reader, runs textbook float64 math in plain loops,
and writes golden JSON in the schema its consumers already read. It imports neither consumer: an
oracle that shares code with the implementation it checks cannot catch that code's bugs.

Each architecture is trusted only after it reproduces the Hugging Face reference within tolerance
(an *anchor* run). After that, goldens for that architecture come from here, without PyTorch.

Status: early. See `docs/plan.md`.
