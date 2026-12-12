| Bench | Arm | Seeds | writes | retention | plasticity | generalisation | generalisation_of_learned | known_held_out | known_bank | held_out_damage | bank_damage | text_loss_drift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| facts | cps-sft | 2 | 30.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | -0.000 |
| facts | cps | 2 | 30.000 | 0.983 | 0.983 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | -0.000 |
| facts | lora-replay | 2 | 30.000 | 0.917 | 1.000 | 0.233 | 0.232 | 0.778 | 1.000 | 0.222 | 0.000 | -0.244 |

## Write diagnostics
- **cps-sft s0**: base held-out 1.000, bank 1.000; writes that did not take: 0/30
- **cps-sft s1**: base held-out 1.000, bank 1.000; writes that did not take: 0/30
- **cps s0**: base held-out 1.000, bank 1.000; writes that did not take: 1/30
  - #5 "Kaquino's capital city is Kaosk.": taught phrasings [True, False], new phrasing False, answer tokens 3, subject tokens 3; offsets_wrong 7, slots_added 11, conditional 10, subject_gate True, keys_rejected 0, offsets_uncovered 0, first_uncovered -1, steps 60, loss_first 8.69, loss_last 0.016
- **cps s1**: base held-out 1.000, bank 1.000; writes that did not take: 0/30
- **lora-replay s0**: base held-out 1.000, bank 1.000; learning rate 5e-05; writes that did not take: 0/30
- **lora-replay s1**: base held-out 1.000, bank 1.000; learning rate 5e-05; writes that did not take: 0/30
