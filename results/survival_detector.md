# Survival-filtered detector (selected on problems 0-81 with paraphrase A, tested on 82-163 with paraphrase B)

73 classes have at least 30 training pairs; their survival rate: median 0.69, share at or above 0.9: 0.10. A pair is a (previous lexical unit, token class); it survives if it also occurs in the paraphrased body.

| detector | classes kept | floor | AUROC vs paraphrased human (prompt B) |
| --- | --- | --- | --- |
| all classes (unfiltered) | all | 5 | 0.573 [0.502, 0.646] |
| all classes (unfiltered) | all | 20 | 0.563 [0.493, 0.636] |
| survival >= 0.6 | 49 | 5 | 0.578 [0.512, 0.636] |
| survival >= 0.6 | 49 | 20 | 0.558 [0.500, 0.621] |
| survival >= 0.7 | 35 | 5 | 0.570 [0.512, 0.627] |
| survival >= 0.7 | 35 | 20 | 0.502 [0.458, 0.551] |
| survival >= 0.8 | 15 | 5 | 0.550 [0.504, 0.596] |
| survival >= 0.8 | 15 | 20 | 0.500 [0.500, 0.500] |
| survival >= 0.9 | 7 | 5 | 0.518 [0.482, 0.554] |
| survival >= 0.9 | 7 | 20 | 0.500 [0.500, 0.500] |
