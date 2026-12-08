from emp_utils import *
from emp_runners import *
import numpy as np
import pandas as pd
import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_arms', type=int, default=2)
    parser.add_argument('--n_outcomes', type=int, default=4)
    parser.add_argument('--n_trials', type=int, default=6)
    parser.add_argument('--n_jobs', type=int, default=-1)
    parser.add_argument('--horizons', type=int, nargs='+', default=None)
    parser.add_argument('--alphas', type=float, nargs='+', default=[0.25])
    parser.add_argument('--termination_arm', action='store_true')
    parser.add_argument('--init_t', type=int, default=0)
    parser.add_argument('--costs', type=float, nargs='+', default=[0])

    ## diagnosticity-specific: the ell prior and the choice policy
    parser.add_argument('--n_ell_samples', type=int, default=200)
    parser.add_argument('--beta_emp', type=float, nargs='+', default=[1.0],
                        help='one or more beta_emp values; paired elementwise with --beta_info')
    parser.add_argument('--beta_info', type=float, nargs='+', default=[1.0],
                        help='one or more beta_info values; paired elementwise with --beta_emp')
    parser.add_argument('--normalise_q', nargs='?', const='prior', default=None, choices=['prior', 'analytic', 'analytic_max'],
                        help="Normalise emp values (see `leaf_q_bounds`): 'prior' (the default when given bare) maps onto the "
                             "ell-prior-weighted means of each ell's worst and best leaf values over the task's histories; 'analytic' maps "
                             "each ell onto [0, 1] with its analytic min and max; 'analytic_max' divides every ell by "
                             "the largest analytic max, K (the number of outcomes). Info values: mapped onto their own min-max range in 'prior' mode, otherwise already normalised by the empty prior's variance.")
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--emp_type', type=str, nargs='+', default=['emp'],
                        choices=['emp', 'emp_lo', 'emp_1', 'emp_hi'],
                        help="Several types (e.g. emp_lo emp_1 emp_hi) split emp into "
                             "one model per type; --target model only.")
    parser.add_argument('--ell_prior', type=str, default='lognormal', choices=['lognormal', 'loguniform'],
                        help="Prior over log ell on --emp_type's slice of --log_ell_bounds: "
                             "N(0, 2) truncated to it, or uniform over it (needs --log_ell_bounds).")
    parser.add_argument('--log_ell_bounds', type=float, nargs=2, default=None,
                        help="bounds on log ell, on top of --emp_type's slice (default: none; "
                             "the lognormal prior's grid stops at +/- 4 sd)")
    parser.add_argument('--target', type=str, default='ell',
                        choices=['ell', 'model'])
    parser.add_argument('--p_model', type=float, nargs='+', default=None,
                        help="Prior over the models: one per --emp_type, then info. "
                             "Default uniform.")
    
    ## greedy sequential design: choose a jointly diagnostic SET of trials instead (see `greedy_design`)
    parser.add_argument('--greedy', type=int, default=None,
                        help="Greedily choose this many trials, each conditioned on the choices "
                             "on the trials before it, instead of scoring every trial under the prior.")
    parser.add_argument('--max_branches', type=int, default=4096,
                        help="--greedy only: branches (possible choice sequences) kept exactly "
                             "before they are resampled.")
    parser.add_argument('--repeats', default='no_elements', choices=['allow', 'no_pairs', 'no_elements'],
                        help="--greedy only: 'allow' any trial to be chosen again; 'no_pairs': never the "
                             "same tuple of rooms twice; 'no_elements': never the same history twice, "
                             "even in a different tuple.")

    parser.add_argument('--expt', type=str, default='arms', choices=['arms','rooms'])
    if parser.parse_known_args()[0].expt == 'rooms':
        parser.add_argument('--n_AFC', type=int, default=2)
        parser.add_argument('--n_room_samples', type=int, default=None)
        parser.add_argument('--known_rooms', action='store_true',
                            help="Also offer KNOWN rooms, whose true transitions are given: each arm "
                                 "split evenly over 1..--max_split outcomes (see `known_room_states`).")
        parser.add_argument('--max_split', type=int, default=None,
                            help="--known_rooms only: most outcomes an arm's transitions split over "
                                 "(default: n_outcomes).")
        parser.add_argument('--known_pairing', default='max_one', choices=['one', 'max_one', 'any'],
                            help="--known_rooms only: known rooms per tuple: 'one' exactly one (the rest "
                                 "observed), 'max_one' at most one, 'any' no limit.")
        parser.add_argument('--min_split', type=int, default=1,
                            help="--known_rooms only: fewest outcomes an arm's transitions split over; "
                                 "0 allows dead buttons that lead nowhere (at least one button always works).")

    args = parser.parse_args()

    ## pair up betas (a single value is broadcast against the other list)
    beta_emps, beta_infos = args.beta_emp, args.beta_info
    if len(beta_emps) == 1:
        beta_emps = beta_emps * len(beta_infos)
    if len(beta_infos) == 1:
        beta_infos = beta_infos * len(beta_emps)
    if len(beta_emps) != len(beta_infos):
        parser.error(f'--beta_emp ({len(args.beta_emp)} values) and --beta_info '
                     f'({len(args.beta_info)} values) must have the same length (or one of them length 1)')
    beta_pairs = list(zip(beta_emps, beta_infos))

    dfs = []
    for beta_emp, beta_info in beta_pairs:
        args.beta_emp, args.beta_info = beta_emp, beta_info
        stem, df = run_one(args)
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)

    ## save (all beta pairs stacked in one file; rows carry beta_emp/beta_info columns)
    out = f'{stem}_{args.greedy}greedy.csv' if args.greedy is not None else f'{stem}_diag.csv'
    print(f'Saving to {out}')
    df.to_csv(out, index=False)


def run_one(args):
    tag = ["noTermination", "Termination"][args.termination_arm]
    stem = (f'useful_saves/diag/{args.expt}/{args.n_arms}arms_{args.n_outcomes}outcomes_'
            f'{args.n_trials}trials_{tag}')
    if args.expt=='rooms':
        stem += f'_{args.n_AFC}AFC'
        if args.known_rooms:
            stem += '_known' + ('' if args.max_split is None else f'_split{args.max_split}')
            stem += '_dead' if args.min_split == 0 else ''
            stem += '' if args.known_pairing == 'one' else f'_{args.known_pairing}'
    stem += f'_{args.target}'
    stem += f'_{args.ell_prior}'
    if args.emp_type != ['emp']:
        stem += '_' + '_'.join(args.emp_type)
    if args.normalise_q:
        stem += '_normQ' + ('' if args.normalise_q == 'prior' else args.normalise_q)
    os.makedirs('useful_saves/diag', exist_ok=True)

    ## run expt
    print('Running diagnosticity sweep with parameters:')
    for k, v in vars(args).items():
        print(f'  {k}: {v}')

    if args.greedy is not None:
        df_greedy = greedy_design(
            args.greedy,
            n_arms=args.n_arms, n_outcomes=args.n_outcomes, n_trials=args.n_trials,
            alphas=args.alphas,
            termination_arm=args.termination_arm, beta_emp=args.beta_emp, beta_info=args.beta_info,
            costs=args.costs,
            n_ell_samples=args.n_ell_samples,
            seed=args.seed,
            emp_type=args.emp_type[0] if len(args.emp_type) == 1 else tuple(args.emp_type),
            log_ell_bounds=args.log_ell_bounds and tuple(args.log_ell_bounds),
            ell_prior=args.ell_prior,
            init_t=args.init_t,
            target=args.target,
            p_model=None if args.p_model is None else tuple(args.p_model),
            expt=args.expt, n_AFC=getattr(args, 'n_AFC', 2),
            n_room_samples=getattr(args, 'n_room_samples', None),
            known_rooms=getattr(args, 'known_rooms', False), max_split=getattr(args, 'max_split', None),
            min_split=getattr(args, 'min_split', 1),
            known_pairing=getattr(args, 'known_pairing', 'one'),
            repeats=args.repeats, max_branches=args.max_branches,
            normalise_q=args.normalise_q,
        )
        return stem, df_greedy

    df_diag = enumerate_diagnosticity(
        n_arms=args.n_arms, n_outcomes=args.n_outcomes, n_trials=args.n_trials,
        alphas=args.alphas,
        termination_arm=args.termination_arm, beta_emp=args.beta_emp,
        horizons=args.horizons, costs=args.costs,
        n_ell_samples=args.n_ell_samples,
        seed=args.seed,
        emp_type=args.emp_type[0] if len(args.emp_type) == 1 else tuple(args.emp_type),
        log_ell_bounds=args.log_ell_bounds and tuple(args.log_ell_bounds),
        ell_prior=args.ell_prior,
        init_t=args.init_t, n_jobs=args.n_jobs,
        target=args.target, beta_info=args.beta_info,
        p_model=None if args.p_model is None else tuple(args.p_model),
        expt=args.expt, n_AFC=getattr(args, 'n_AFC', 2),
        n_room_samples=getattr(args, 'n_room_samples', None),
        known_rooms=getattr(args, 'known_rooms', False), max_split=getattr(args, 'max_split', None),
        min_split=getattr(args, 'min_split', 1),
        known_pairing=getattr(args, 'known_pairing', 'one'),
        normalise_q=args.normalise_q,
    )
    return stem, df_diag


if __name__ == '__main__':
    main()
