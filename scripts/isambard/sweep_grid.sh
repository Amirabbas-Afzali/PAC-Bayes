# Shared grid of the n-sweep (sourced by 16-18). Task index -> (r, n, seed):
#   seed = SEEDS[i % 3], r = RS[(i / 3) % 3], n = NS[i / 9]   (81 tasks: 0-80)
# Seed k trains with --seed k on the subset of subsample seed k - 1 (seed 1 = the runs so far).
# The pool tail RESERVE = 4,000 is held back (2,000 labelled held-out + 2,000 fresh unlabelled
# prompts), so the largest n is 28,984 - 4,000 = 24,984.
RS=(2 4 8)
NS=(1000 2000 3000 4000 8000 12000 16000 20000 24984)
SEEDS=(1 2 3)
RESERVE=4000
grid_task() {
    SEED=${SEEDS[$(( $1 % 3 ))]}
    R=${RS[$(( ($1 / 3) % 3 ))]}
    N=${NS[$(( $1 / 9 ))]}
    SS=$(( SEED - 1 ))
}
