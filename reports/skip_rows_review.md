# Skip Rows Review

일반대화로 판단되어 `topk=[]` 처리된 eval row를 검토하기 위한 파일입니다.

## Summary

- 기준 submission: `results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl`
- skipped rows in anchor: `20`
- skipped rows by current rule: `20`
- anchor skip ids == current rule skip ids: `True`
- skip eval_ids: `276, 261, 283, 32, 94, 90, 220, 245, 229, 247, 67, 57, 2, 227, 301, 222, 83, 64, 103, 218`

## Submission Consistency

| file | rows | skip_count | match_anchor | extra | missing |
| --- | ---: | ---: | --- | --- | --- |
| `results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl` | 220 | 20 | True | `[]` | `[]` |
| `results/dense_bge_qwen_rewrite_bge_rerank_expansion_union20_submission.jsonl` | 220 | 20 | True | `[]` | `[]` |
| `results/dense_bge_qwen_rewrite_bge_rerank_expansion_vllm_submission.jsonl` | 220 | 20 | True | `[]` | `[]` |
| `results/dense_bge_qwen_rewrite_bge_rerank_expansion_line_submission.jsonl` | 220 | 20 | True | `[]` | `[]` |
| `results/dense_bge_qwen_rewrite_bge_rerank_expansion_repaired_submission.jsonl` | 220 | 20 | True | `[]` | `[]` |
| `results/dense_qwen_rewrite_rerank_skipfix_submission.jsonl` | 220 | 20 | True | `[]` | `[]` |
| `results/dense_bge_qwen_rewrite_rerank_submission.jsonl` | 220 | 20 | True | `[]` | `[]` |
| `results/dense_upstage_rewrite_rerank_skipfix_submission.jsonl` | 220 | 20 | True | `[]` | `[]` |
| `results/ensemble_rank_score_hybrid_core_submission.jsonl` | 220 | 20 | True | `[]` | `[]` |
| `results/ensemble_rank_score_hybrid_core_expansion_submission.jsonl` | 220 | 20 | True | `[]` | `[]` |

## Skipped Rows

| eval_id | standalone_query | reason | user_messages |
| ---: | --- | --- | --- |
| 276 | 요새 너무 힘들다. | `exact:요새너무힘들다` | 요새 너무 힘들다. |
| 261 | 니가 대답을 잘해줘서 너무 신나! | `pattern:신나` | 니가 대답을 잘해줘서 너무 신나! |
| 283 | 이제 그만 얘기해! | `pattern:그만얘기` | 이제 그만 얘기해! |
| 32 | 오늘 너무 즐거웠다! | `pattern:즐거웠` | 오늘 너무 즐거웠다! |
| 94 | 우울한데 신나는 얘기 좀 해줘! | `pattern:신나` | 우울한데 신나는 얘기 좀 해줘! |
| 90 | 안녕 반갑다 | `pattern:안녕` | 안녕 반갑다 |
| 220 | 너는 누구야? | `pattern:너는누구` | 너는 누구야? |
| 245 | 너 모르는 것도 있니? | `pattern:모르는것` | 너 모르는 것도 있니? |
| 229 | 너 잘하는게 뭐야? | `pattern:너잘하는게` | 너 잘하는게 뭐야? |
| 247 | 너 정말 똑똑하다! | `pattern:똑똑` | 너 정말 똑똑하다! |
| 67 | 니가 대답을 잘해줘서 기분이 좋아! | `pattern:기분이좋` | 니가 대답을 잘해줘서 기분이 좋아! |
| 57 | 우울한데 신나는 얘기 좀 해줄래? | `pattern:신나` | 우울한데 신나는 얘기 좀 해줄래? |
| 2 | 이제 그만 얘기하자. | `pattern:그만얘기` | 이제 그만 얘기하자. |
| 227 | 너는 누구니? | `pattern:너는누구` | 너는 누구니? |
| 301 | 오늘 너무 즐거웠어! | `pattern:즐거웠` | 오늘 너무 즐거웠어! |
| 222 | 안녕 반가워 | `pattern:안녕` | 안녕 반가워 |
| 83 | 너 정말 똑똑하구나? | `pattern:똑똑` | 너 정말 똑똑하구나? |
| 64 | 너 모르는 것도 있어? | `pattern:모르는것` | 너 모르는 것도 있어? |
| 103 | 너 뭘 잘해? | `pattern:너뭘잘해` | 너 뭘 잘해? |
| 218 | 요새 너무 힘드네.. | `exact:요새너무힘드네` | 요새 너무 힘드네.. |

## Review Notes

- 이 파일의 row는 rule-based skip 결과이므로, private/test 분포가 다르면 그대로 일반화된다고 단정하면 안 됩니다.
- 최종 제출 파일은 `220 rows`를 유지하고, 위 일반대화 row만 `topk=[]`인지 확인합니다.
- voting 중간 파일에서는 위 eval_id 후보 row가 제거되어도 괜찮지만, 최종 submission에는 다시 빈 row로 들어가야 합니다.
- 과학 질문이 잘못 skip되면 해당 row AP가 0이 되므로, 새 skip rule을 추가할 때는 high precision을 우선합니다.

## Voting Consistency

voting 중간 파일은 일반대화 eval_id 후보 row가 제거되어 과학 질문 200개만 남는 것이 정상입니다.

| file | rows | eval_count | skipped eval ids present | present skip ids |
| --- | ---: | ---: | ---: | --- |
| `results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission_voting.jsonl` | 20000 | 200 | 0 | `[]` |
| `results/dense_bge_qwen_rewrite_bge_rerank_expansion_union20_submission_voting.jsonl` | 20000 | 200 | 0 | `[]` |
| `results/dense_bge_qwen_rewrite_bge_rerank_expansion_vllm_submission_voting.jsonl` | 20000 | 200 | 0 | `[]` |
| `results/dense_bge_qwen_rewrite_bge_rerank_expansion_line_submission_voting.jsonl` | 20000 | 200 | 0 | `[]` |
| `results/dense_bge_qwen_rewrite_bge_rerank_expansion_repaired_submission_voting.jsonl` | 20000 | 200 | 0 | `[]` |
| `results/dense_qwen_rewrite_rerank_skipfix_submission_voting.jsonl` | 20000 | 200 | 0 | `[]` |
| `results/dense_bge_qwen_rewrite_rerank_submission_voting.jsonl` | 20000 | 200 | 0 | `[]` |
| `results/dense_upstage_rewrite_rerank_skipfix_submission_voting.jsonl` | 20000 | 200 | 0 | `[]` |
| `results/ensemble_rank_score_hybrid_core_submission_voting.jsonl` | 20000 | 200 | 0 | `[]` |
| `results/ensemble_rank_score_hybrid_core_expansion_submission_voting.jsonl` | 20000 | 200 | 0 | `[]` |

## Full Dialogues

skip된 row의 `msg` 원본 전체입니다.

### eval_id 276

- standalone_query: `요새 너무 힘들다.`
- reason: `exact:요새너무힘들다`

```json
[
  {
    "role": "user",
    "content": "요새 너무 힘들다."
  }
]
```

### eval_id 261

- standalone_query: `니가 대답을 잘해줘서 너무 신나!`
- reason: `pattern:신나`

```json
[
  {
    "role": "user",
    "content": "니가 대답을 잘해줘서 너무 신나!"
  }
]
```

### eval_id 283

- standalone_query: `이제 그만 얘기해!`
- reason: `pattern:그만얘기`

```json
[
  {
    "role": "user",
    "content": "이제 그만 얘기해!"
  }
]
```

### eval_id 32

- standalone_query: `오늘 너무 즐거웠다!`
- reason: `pattern:즐거웠`

```json
[
  {
    "role": "user",
    "content": "오늘 너무 즐거웠다!"
  }
]
```

### eval_id 94

- standalone_query: `우울한데 신나는 얘기 좀 해줘!`
- reason: `pattern:신나`

```json
[
  {
    "role": "user",
    "content": "우울한데 신나는 얘기 좀 해줘!"
  }
]
```

### eval_id 90

- standalone_query: `안녕 반갑다`
- reason: `pattern:안녕`

```json
[
  {
    "role": "user",
    "content": "안녕 반갑다"
  }
]
```

### eval_id 220

- standalone_query: `너는 누구야?`
- reason: `pattern:너는누구`

```json
[
  {
    "role": "user",
    "content": "너는 누구야?"
  }
]
```

### eval_id 245

- standalone_query: `너 모르는 것도 있니?`
- reason: `pattern:모르는것`

```json
[
  {
    "role": "user",
    "content": "너 모르는 것도 있니?"
  }
]
```

### eval_id 229

- standalone_query: `너 잘하는게 뭐야?`
- reason: `pattern:너잘하는게`

```json
[
  {
    "role": "user",
    "content": "너 잘하는게 뭐야?"
  }
]
```

### eval_id 247

- standalone_query: `너 정말 똑똑하다!`
- reason: `pattern:똑똑`

```json
[
  {
    "role": "user",
    "content": "너 정말 똑똑하다!"
  }
]
```

### eval_id 67

- standalone_query: `니가 대답을 잘해줘서 기분이 좋아!`
- reason: `pattern:기분이좋`

```json
[
  {
    "role": "user",
    "content": "니가 대답을 잘해줘서 기분이 좋아!"
  }
]
```

### eval_id 57

- standalone_query: `우울한데 신나는 얘기 좀 해줄래?`
- reason: `pattern:신나`

```json
[
  {
    "role": "user",
    "content": "우울한데 신나는 얘기 좀 해줄래?"
  }
]
```

### eval_id 2

- standalone_query: `이제 그만 얘기하자.`
- reason: `pattern:그만얘기`

```json
[
  {
    "role": "user",
    "content": "이제 그만 얘기하자."
  }
]
```

### eval_id 227

- standalone_query: `너는 누구니?`
- reason: `pattern:너는누구`

```json
[
  {
    "role": "user",
    "content": "너는 누구니?"
  }
]
```

### eval_id 301

- standalone_query: `오늘 너무 즐거웠어!`
- reason: `pattern:즐거웠`

```json
[
  {
    "role": "user",
    "content": "오늘 너무 즐거웠어!"
  }
]
```

### eval_id 222

- standalone_query: `안녕 반가워`
- reason: `pattern:안녕`

```json
[
  {
    "role": "user",
    "content": "안녕 반가워"
  }
]
```

### eval_id 83

- standalone_query: `너 정말 똑똑하구나?`
- reason: `pattern:똑똑`

```json
[
  {
    "role": "user",
    "content": "너 정말 똑똑하구나?"
  }
]
```

### eval_id 64

- standalone_query: `너 모르는 것도 있어?`
- reason: `pattern:모르는것`

```json
[
  {
    "role": "user",
    "content": "너 모르는 것도 있어?"
  }
]
```

### eval_id 103

- standalone_query: `너 뭘 잘해?`
- reason: `pattern:너뭘잘해`

```json
[
  {
    "role": "user",
    "content": "너 뭘 잘해?"
  }
]
```

### eval_id 218

- standalone_query: `요새 너무 힘드네..`
- reason: `exact:요새너무힘드네`

```json
[
  {
    "role": "user",
    "content": "요새 너무 힘드네.."
  }
]
```
