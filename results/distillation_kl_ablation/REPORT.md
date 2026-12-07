# KL diagnostic: development only

Teacher seed 0; same datasets and budgets; KL coefficient 0.001. No checkpoint selection from this diagnostic.

- reach, 3 bits, kd: action-MSE recipe 65%; KL-weighted recipe 50%.
- reach, 3 bits, kd_rl: action-MSE recipe 10%; KL-weighted recipe 40%.
- push, 4 bits, kd: action-MSE recipe 25%; KL-weighted recipe 30%.
- push, 4 bits, kd_rl: action-MSE recipe 30%; KL-weighted recipe 20%.

Effects differ across task and stage; one seed does not justify a general claim. The final primary holdout excludes these KL checkpoints. See results.json for per-episode outcomes, validation MSE/KL and unchanged controls.
