# qwen4 engine data

`qwen4-mtp-vocab.txt`: the MTP drafter's vocabulary shortlist for Qwen4-35B-A3B (248,320 tokens), 106,056 ids in
`llama-mtp-vocab-v1` form (the draft head scores these rows only). From Basalt's `data/draft-vocab/qwen4-mtp.txt`
(jesdga95/basalt, MIT, Copyright (c) the Basalt authors): its base tier and added ids, merged and sorted. Built into
the engine as the default `NS_QW4_DRAFT_MAP` for a 248,320-token model; `NS_QW4_DRAFT_MAP=0` turns it off.
