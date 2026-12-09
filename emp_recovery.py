from emp_runners import gen_arms, gen_rooms, fit_emp, emp_ell_bounds, log_ell_prior
from emp_utils import KNOWN_PREFIX, canonical_states, canonical_count_matrix, array_to_hist, canonicalise_histories, top_n_pareto, pareto_front_idx
import pandas as pd
import numpy as np
from tqdm import tqdm
from joblib import Parallel, delayed
from tqdm_joblib import tqdm_joblib
import argparse
import ast
import os

def load_diag_histories(args, term):
    """The `args.n_rooms` most diagnostic histories for this design.

    The diagnosticity tables sweep alpha / horizon / cost, so they must be
    filtered down to the condition being recovered before ranking -- otherwise
    the top of the table is just whichever alpha happens to score highest, and
    the same history reappears once per condition.

    `--diag_target model` ranks by how well a history separates the empowerment
    agent from the info-seeking one (model recovery); `--diag_target ell` ranks
    by how well it separates ells (parameter recovery).

    For `--expt rooms` each row is a tuple of `args.n_AFC` histories to choose
    between, ranked and de-duplicated by `pair_str`.

    `--diag_source greedy` reads the `diag_sweep.py --greedy <top_n>` output
    instead: a set of `--top_n` trials chosen to be jointly diagnostic (see
    `greedy_design`), taken in the order they were chosen rather than ranked by
    `--diag_cols`.

    `--normalise_q [prior|analytic|analytic_max]` reads the matching `diag_sweep.py --normalise_q`
    output instead, i.e. trials scored with the emp Q-values normalised.

    `--known_rooms` (rooms only, with `--max_split`, `--min_split` and
    `--known_pairing`) reads the matching `diag_sweep.py --known_rooms` output.

    Returns (histories, known). histories is a list of histories, each
    `(((arm, outcome), count), ...)`, or for rooms a list of tuples of them;
    known is None for arms, and for rooms, per tuple, which rooms are KNOWN
    (their `history_str_{r}` starts with 'known:'; the history is then the
    room's 0/1 support matrix).
    """
    rooms = args.expt == 'rooms'
    if rooms:
        path = (f'useful_saves/diag/{args.expt}/{args.n_arms}arms_{args.n_outcomes}outcomes_'
                f'{args.n_trials}trials_{term}_{args.n_AFC}AFC{known_suffix(args)}_{args.diag_target}_{args.ell_prior}')
    else:
        path = (f'useful_saves/diag/{args.expt}/{args.n_arms}arms_{args.n_outcomes}outcomes_'
                f'{args.n_trials}trials_{term}_{args.diag_target}_{args.ell_prior}')
    if 'emp' not in args.agent_types:
        emp_types = [t for t in args.agent_types if t.startswith('emp')]
        path += '_' + '_'.join(emp_types)
    if args.normalise_q:
        path += '_normQ' + ('' if args.normalise_q == 'prior' else args.normalise_q)
    path += f'_{args.top_n}greedy.csv' if args.diag_source == 'greedy' else '_diag.csv'
    df_diag = pd.read_csv(path)

    ## keep only the rows generated under this run's design (rooms are valued at their leaf, so no horizon)
    sel = df_diag
    conds = (('alpha', args.alpha), ('cost', args.cost)) if rooms else \
            (('alpha', args.alpha), ('horizon', args.horizon), ('cost', args.cost))
    for col, val in conds:
        if col in sel.columns:
            match = sel.loc[np.isclose(sel[col].astype(float), float(val))]
            if match.empty:
                raise ValueError(
                    f'{path} has no rows with {col}={val} '
                    f'(available: {sorted(sel[col].unique())})'
                )
            sel = match

    ## greedy set: already one row per chosen trial, taken in the order chosen
    if args.diag_source == 'greedy':
        sel = sel.sort_values('step')

    else:
        ## one row per history (or tuple of histories), keeping its best score on the first objective
        key = 'pair_str' if rooms else 'history'
        missing = [c for c in args.diag_cols if c not in sel.columns]
        if missing:
            raise ValueError(f'{path} has no column(s) {missing} (available: {list(sel.columns)})')
        sel = sel.sort_values(args.diag_cols[0], ascending=False).drop_duplicates(key)

        ## the top_n most diagnostic by Pareto rank over diag_cols (or, by default, just the
        ## first Pareto layer)
        if args.top_n is None:
            if len(args.diag_cols) == 1:
                raise ValueError('--top_n is required with a single --diag_cols objective '
                                 '(its first Pareto layer is just the tied maxima)')
            sel = sel.dropna(subset=args.diag_cols)
            sel = sel.iloc[pareto_front_idx(*(sel[c].to_numpy() for c in args.diag_cols))]
        else:
            if len(sel) < args.top_n:
                raise ValueError(
                    f'{path} only has {len(sel)} distinct histories for this condition, '
                    f'but --top_n={args.top_n} were requested'
                )
            sel = top_n_pareto(sel, n=args.top_n, cols=args.diag_cols)

    ## cycled until n_rooms is reached
    sel = sel.iloc[np.arange(args.n_rooms) % len(sel)].reset_index(drop=True)

    if rooms:
        n_AFC = sum(c.startswith('history_') and c[len('history_'):].isdigit() for c in sel.columns)
        if n_AFC != args.n_AFC:
            raise ValueError(f'{path} has {n_AFC}-AFC tuples, but --n_AFC={args.n_AFC} was requested')
        histories = [tuple(ast.literal_eval(row[f'history_{r}']) for r in range(n_AFC))
                     for _, row in sel.iterrows()]
        known = [tuple(str(row[f'history_str_{r}']).startswith(KNOWN_PREFIX) for r in range(n_AFC))
                 for _, row in sel.iterrows()]
        return histories, known

    return [ast.literal_eval(h) for h in sel['history']], None


def known_suffix(args):
    """The filename part `diag_sweep.py` adds for its known-rooms options ('' without --known_rooms)."""
    if not getattr(args, 'known_rooms', False):
        return ''
    return ('_known' + ('' if args.max_split is None else f'_split{args.max_split}')
            + ('_dead' if args.min_split == 0 else '')
            + ('' if args.known_pairing == 'one' else f'_{args.known_pairing}'))


def main():
    
    ## init expt
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_arms', type=int, default=2)
    parser.add_argument('--n_outcomes', type=int, default=4)
    parser.add_argument('--n_trials', type=int, default=8)
    parser.add_argument('--n_rooms', type=int, default=25)
    parser.add_argument('--alpha', type=float, default=0.4)
    parser.add_argument('--log_ell_bounds', type=float, default=None, nargs=2,
                        help='bounds on generative and fitted log ell (default: unbounded)')
    parser.add_argument('--ell_prior', choices=['lognormal', 'loguniform'], default='lognormal',
                        help="Distribution to sample generative log ells from: N(0, 2) truncated to the "
                             "agent type's slice of --log_ell_bounds, or uniform over it (needs finite bounds).")
    parser.add_argument('--optimizer', choices=['lbfgsb', 'de'], default='lbfgsb',
                        help="'lbfgsb': multi-start L-BFGS-B, allows open --log_ell_bounds; "
                             "'de': differential evolution, needs finite bounds.")
    parser.add_argument('--n_starts', type=int, default=10,
                        help='starting points for --optimizer lbfgsb')
    parser.add_argument('--beta_bounds', type=float, default=(0.001, 100), nargs=2)
    parser.add_argument('--fit_alpha', action='store_true',
                        help="Whether to fit the agent's alpha (Dirichlet concentration) or keep it fixed at "
                             "the generative value")
    parser.add_argument('--alpha_bounds', type=float, default=(0.001, 1.0), nargs=2,
                        help='bounds on generative and fitted'
                             'agent alpha; must be > 0')
    parser.add_argument('--cost', type=float, default=0.0)
    parser.add_argument('--horizon', type=int, default=1)
    parser.add_argument('--init_t', type=int, default=1)
    parser.add_argument('--n_sims', type=int, default=100)
    parser.add_argument('--n_jobs', type=int, default=-1)
    parser.add_argument('--agent_types', nargs='+', default=[
        'emp',
        'info'
                                                              ],
                        choices=['emp', 'emp_lo', 'emp_1', 'emp_hi', 'info'],
                        help="Models to generate from and fit. Pass "
                             "'emp_lo emp_1 emp_hi' in place of 'emp' to split "
                             "the empowerment agent by ell<1, ell=1 and ell>1.")
    parser.add_argument('--gen_data', action='store_true')
    parser.add_argument('--seed', type=int, default=None,
                        help='Seed for the generative parameters (default: fresh entropy).')
    parser.add_argument('--skip_recovery', action='store_true')
    parser.add_argument('--termination_arm', action='store_true')

    
    ### expt type
    parser.add_argument('--expt', type=str, default='arms', choices=['rooms', 'arms'])
    
    ## horizons task
    parser.add_argument('--preset_histories', action='store_true')
    parser.add_argument('--n_subseq_trials', type=int, default=1)

    ## room task
    parser.add_argument('--n_AFC', type=int, default=2)
    parser.add_argument('--known_rooms', action='store_true',
                        help="Use the diagnostic tuples of `diag_sweep.py --known_rooms`, which may "
                             "include KNOWN rooms (true transitions given); with the same --max_split, "
                             "--min_split and --known_pairing as that sweep.")
    parser.add_argument('--max_split', type=int, default=None)
    parser.add_argument('--min_split', type=int, default=1)
    parser.add_argument('--known_pairing', default='one', choices=['one', 'max_one', 'any'])

    parser.add_argument('--diag_target', choices=['model', 'ell'], default='model')
    parser.add_argument('--diag_source', choices=['ranked', 'greedy'], default='ranked',
                        help="'ranked': the top single-trial scores of `diag_sweep.py` (by --diag_cols); "
                             "'greedy': the jointly diagnostic set of `diag_sweep.py --greedy`, in order.")
    parser.add_argument('--diag_cols', nargs='+', default=['mi_model'],
                        help='Diagnosticity columns to maximise jointly (Pareto layers) when picking preset histories.')
    parser.add_argument('--normalise_q', nargs='?', const='prior', default=None, choices=['prior', 'analytic', 'analytic_max'],
                        help='Use the diagnostic trials of `diag_sweep.py --normalise_q [prior|analytic|analytic_max]` (preset histories only).')
    parser.add_argument('--top_n', type=int, default=None,
                        help='Number of distinct preset histories to pick, by Pareto rank; repeated cyclically '
                             'up to --n_rooms. Required for a single objective; with several, '
                             'defaults to the whole first Pareto layer. With --diag_source greedy, '
                             'the size of the greedy set (required).')

    args = parser.parse_args()

    term = ["noTermination", "Termination"][args.termination_arm]
    if args.diag_source == 'greedy' and args.top_n is None:
        parser.error('--diag_source greedy needs --top_n (the size of the greedy set)')

    ## rooms task: every choice is between preset histories, and all of it is scored
    rooms = args.expt == 'rooms'
    if args.known_rooms and not rooms:
        parser.error('--known_rooms needs --expt rooms')
    if rooms:
        args.preset_histories = True
    init_t = 0 if args.preset_histories else args.init_t

    ## pathname for saving
    if rooms:
        stem = (f'useful_saves/recovery/{args.expt}/{args.n_arms}arms_{args.n_outcomes}outcomes_'
                f'{args.n_trials}trials_{args.n_sims}sims_'
                f'{args.alpha}alpha_{args.cost}cost_{term}_{args.n_AFC}AFC{known_suffix(args)}_{args.n_rooms}rooms_{args.diag_target}target')
    else:
        stem = (f'useful_saves/recovery/{args.expt}/{args.n_arms}arms_{args.n_outcomes}outcomes_'
                f'{args.n_trials}trials_{args.n_sims}sims_{args.horizon}h_'
                f'{args.alpha}alpha_{args.cost}cost_{term}')
        if args.preset_histories:
            stem += f'_preset_{args.n_rooms}rooms_{args.n_subseq_trials}subseq_{args.diag_target}target'
    if args.preset_histories:
        if args.diag_source == 'greedy':
            stem += f'_{args.top_n}greedy'
        else:
            stem += f'_top{args.top_n or "front"}_{"-".join(args.diag_cols)}'
        if args.normalise_q:
            stem += '_normQ' + ('' if args.normalise_q == 'prior' else args.normalise_q)
    stem += f'_{args.ell_prior}'
    if args.fit_alpha:
        stem += f'_fitAlpha'

    if args.gen_data:
        print('EMP RECOVERY')
        print(f'Generating {args.n_sims} datasets with following settings:')
        print(f'  - Number of arms: {args.n_arms}')
        print(f'  - Number of outcomes: {args.n_outcomes}')
        print(f'  - Number of trials: {args.n_trials}')
        print(f'  - Expt type: {args.expt}')
        print(f'  - Number of rooms: {args.n_rooms}')
        if rooms:
            print(f'  - N AFC: {args.n_AFC}')
        print(f'  - Alpha: {args.alpha}')
        print(f'  - Fitting alpha: {args.fit_alpha}'
              + (f' (in {tuple(args.alpha_bounds)})' if args.fit_alpha else ''))
        print(f'  - Horizon: {args.horizon}')
        print(f'  - Cost: {args.cost}')
        print(f'  - Initial trial: {init_t}')
        print(f'  - Termination arm: {args.termination_arm}')
        print(f'  - Agent types: {args.agent_types}')
        print(f'  - Preset histories: {args.preset_histories}')
        print(f'  - N subsequent trials: {args.n_subseq_trials}')
        print(f'  - Normalised-Q diagnostic trials: {args.normalise_q}')

        ## load preset histories with the largest diagnosticity scores
        if args.preset_histories:
            diag_histories, diag_known = load_diag_histories(args, term)
            print(f'  - Diagnosticity target: {args.diag_target}')
            if args.diag_source == 'greedy':
                print(f'  - Greedy set of {args.top_n} trials '
                      f'({len(set(diag_histories))} distinct) cycled to {args.n_rooms} rooms')
            else:
                print(f'  - Pareto objectives: {args.diag_cols}, '
                      f'{f"top {args.top_n}" if args.top_n else "first layer"} '
                      f'({len(set(diag_histories))} distinct) cycled to {args.n_rooms} rooms')
            if rooms:
                print(f'  - Loaded {len(diag_histories)} diagnostic {args.n_AFC}-AFC tuples '
                      f'(observed lengths {sorted({sum(c for _, c in h) for hs, kn in zip(diag_histories, diag_known) for h, k in zip(hs, kn) if not k})}, '
                      f'{sum(map(sum, diag_known))} known rooms)')
            else:
                print(f'  - Loaded {len(diag_histories)} diagnostic histories '
                      f'(lengths {sorted({sum(c for _, c in h) for h in diag_histories})})')
        else:
            diag_histories, diag_known = None, None

        # Define the worker function
        def _gen_single_sim(sim_id, args, agent_type, rng):
            
            ## Sample log ell over this type's slice of the bounds (the whole
            ## range for 'emp', log ell=0 for 'emp_1')
            if agent_type == 'info':
                ell = None
            else:
                lo, hi = emp_ell_bounds(agent_type, args.log_ell_bounds)
                if lo == hi:
                    log_ell = lo
                else:
                    ## N(0, 2) truncated to the type's slice, or uniform over it
                    dist = log_ell_prior(agent_type, args.log_ell_bounds, args.ell_prior)[0]
                    log_ell = dist.rvs(random_state=rng)
                ell = float(np.exp(log_ell))
            beta = rng.uniform(*args.beta_bounds)

            ## the alpha the agent infers with: the bandits' own, or a misspecified one
            if args.fit_alpha:
                agent_alpha = rng.uniform(*args.alpha_bounds)
            else:
                agent_alpha = args.alpha

            # Generate data
            if rooms:
                sim_tmp = gen_rooms(
                    n_arms=args.n_arms,
                    n_outcomes=args.n_outcomes,
                    n_trials=args.n_trials,
                    n_rooms=args.n_rooms,
                    alpha=args.alpha,
                    ell=ell,
                    cost=args.cost,
                    beta=beta,
                    termination_arm=args.termination_arm,
                    diag_histories=diag_histories,
                    diag_known=diag_known,
                    agent_alpha=agent_alpha,
                )
            else:
                sim_tmp = gen_arms(
                    n_arms=args.n_arms,
                    n_outcomes=args.n_outcomes,
                    n_trials=args.n_trials,
                    n_rooms=args.n_rooms,
                    alpha=args.alpha,
                    ell=ell,
                    horizon=args.horizon,
                    cost = args.cost,
                    beta=beta,
                    termination_arm=args.termination_arm,

                    ## horizons task
                    diag_histories=diag_histories,
                    n_subseq_trials=args.n_subseq_trials,
                    agent_alpha=agent_alpha,
                )
            sim_tmp['subject_id'] = [sim_id] * len(sim_tmp['room'])
            sim_tmp['agent_type'] = [agent_type] * len(sim_tmp['room'])

            return sim_tmp

        ## parallellise
        agent_type_ids = []
        for agent_type in args.agent_types:
            agent_type_ids += [agent_type] * args.n_sims
        n_sims_total = len(agent_type_ids)

        ## an independent generator per sim, passed in explicitly: a pickled
        ## scipy distribution carries a frozen copy of its random state, so
        ## without random_state every joblib task would draw the same ell
        rngs = [np.random.default_rng(ss) for ss in np.random.SeedSequence(args.seed).spawn(n_sims_total)]
        with tqdm_joblib(tqdm(desc="Generating datasets", total=n_sims_total, ncols=100, unit='sim', mininterval=1)):
            results = Parallel(n_jobs=args.n_jobs)(
                delayed(_gen_single_sim)(sim_id, args, agent_type, rngs[sim_id])
                for sim_id, agent_type in enumerate(agent_type_ids)
            )

        ## each results is a dictionary. we now need to convert each to a DataFrame and concatenate them into a single DataFrame.
        df_sim = pd.concat([pd.DataFrame.from_dict(res) for res in results], ignore_index=True)
        print(f"Generated {len(df_sim)} rows of data.")

        ## add other useful info
        df_sim['n_arms'] = args.n_arms
        df_sim['n_outcomes'] = args.n_outcomes
        df_sim['n_trials'] = args.n_trials
        df_sim['n_rooms'] = args.n_rooms
        df_sim['alpha'] = args.alpha
        df_sim['termination_arm'] = args.termination_arm
        df_sim['cost'] = args.cost
        df_sim['expt'] = args.expt
        if rooms:
            df_sim['n_AFC'] = args.n_AFC

        # Reorder columns so that 'id' (the sim's subject_id) is first
        df_sim = df_sim.rename(columns={'subject_id': 'id'})
        cols = df_sim.columns.tolist()
        cols = ['id'] + [c for c in cols if c != 'id']
        df_sim = df_sim[cols]

        ## canonicalise histories (rooms histories are already canonical, from the diag table)
        if not rooms:
            df_sim = canonicalise_histories(df_sim, args.n_arms, args.n_outcomes)

        ## Save
        print('saving...')
        os.makedirs(os.path.dirname(stem), exist_ok=True)
        path = f'{stem}.csv'
        df_sim.to_csv(path, index=False)

        print(f"Saved {len(df_sim)} rows to {path}")

    
    ## or preload existing data
    else:
        path = f'{stem}.csv'
        df_sim = pd.read_csv(path)

    ## rename subject_id to id for consistency
    if 'subject_id' in df_sim.columns:
        df_sim = df_sim.rename(columns={'subject_id': 'id'})

    ## fit data
    if not args.skip_recovery:
        param_bounds = [
            args.log_ell_bounds,
            args.beta_bounds
        ]
        print('fitting')
        df_fits = fit_emp(
            df_ppt=df_sim,
            agent_types=args.agent_types,
            param_bounds=param_bounds,
            horizon=args.horizon,
            init_t=init_t,
            n_jobs=args.n_jobs,
            optimizer=args.optimizer,
            n_starts=args.n_starts,
            alpha_bounds=args.alpha_bounds if args.fit_alpha else None,
            seed=args.seed,
            verbose=True
        )

        ## add the generative params back in 
        for sim in range(len(df_sim['id'].unique())):
            df_fits.loc[df_fits['id']==sim, 'gen_agent_type'] = df_sim.loc[df_sim['id']==sim, 'agent_type'].iloc[0]
            df_fits.loc[df_fits['id']==sim, 'gen_ell'] = df_sim.loc[df_sim['id']==sim, 'gen_ell'].iloc[0]
            df_fits.loc[df_fits['id']==sim, 'gen_beta'] = df_sim.loc[df_sim['id']==sim, 'gen_beta'].iloc[0]
            ## data generated before agent alpha existed came from agents inferring with --alpha
            df_fits.loc[df_fits['id']==sim, 'gen_agent_alpha'] = (
                df_sim.loc[df_sim['id']==sim, 'gen_agent_alpha'].iloc[0]
                if 'gen_agent_alpha' in df_sim.columns else args.alpha)
        df_fits['gen_log_ell'] = np.log(df_fits['gen_ell'].astype(float))

        ## save fits
        path = f'{stem}_fits.csv'
        df_fits.to_csv(path, index=False)
        print(f"Saved fits to {path}")

if __name__ == '__main__':
    main()