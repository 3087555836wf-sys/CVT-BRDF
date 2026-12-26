# Weights are intentionally absent

The manuscript state dictionaries are not distributed in this repository. Use only a separately authorized full checkpoint. Extraction requires all encoder and decoder parameters. The SHA-256 identities below are computed over original file bytes, not tensor sums.

| Code dimension | Full state dictionary | Historical decoder state |
|---|---|---|
| 7 | `136a9a6c607282cbcc47a65b06da426ca5f4a07b2a794ffd4aebeb38e04eb7ff` | `5da9d865f3397836fa5f39fb97625b34caab2cecf711a6ce56a59bafcba64221` |

For a newly trained checkpoint use the trusted-local switch as described in the README. Extraction emits a new digest even when decoder tensor values agree with the historical receiver. Do not use the portable serialization for historical storage accounting.
