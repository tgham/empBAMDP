import ast
import os
import itertools
import numpy as np
import pandas as pd
from emp_utils import *
from scipy.optimize import bisect, brentq, minimize, differential_evolution
from scipy.special import softmax as _softmax
from scipy.special import logsumexp, log_softmax
from joblib import Parallel, delayed, effective_n_jobs
import warnings
from tqdm_joblib import tqdm_joblib
from scipy.stats import truncnorm, uniform

from emp_utils import canonical_states, canonical_count_matrix, array_to_hist, canon_to_concrete
from emp_models import make_agent
warnings.filterwarnings('ignore')


def run_emp(df_ppt, ell=1, horizon = None, init_t = 0, beta = 1, verbose=False):
    """Simulate an empowerment-bandit agent yoked to participants' actual trial
    sequences. Returns a tidy DataFrame, one row per (id, room, trial),
    tagged with `ell`, so results from several ell-agents can be pd.concat'd.
    """
    ## extract info from df_ppt
    n_trials = int(df_ppt['n_trials'].values[0])
    n_outcomes = int(df_ppt['n_outcomes'].values[0])
    n_arms = int(df_ppt['n_arms'].values[0])
    n_rooms = int(df_ppt['n_rooms'].values[0])  
    alpha = float(df_ppt['alpha'].values[0])
    termination_arm = bool(df_ppt['termination_arm'].values[0])
    cost = float(df_ppt['cost'].values[0]) if 'cost' in df_ppt.columns else 0.0
    n_actions = n_arms + int(termination_arm)
    terminate_idx = n_arms if termination_arm else None

    records = []

    ## emp agent at this ell, or info-seeking agent if ell is None; memo shared across subjects and rooms
    agent = make_agent(n_arms, n_outcomes, alpha, ell, termination_arm, cost)

    # for pid in df_ppt['id'].unique():
    if verbose:
        print(f'Running run_emp for ell={ell}, horizon={horizon}, cost={cost}, termination_arm={termination_arm}, init_t={init_t}, beta={beta}')
        pbar = tqdm(range(len(df_ppt['id'].unique())), desc='Subjects')
    for p in range(len(df_ppt['id'].unique())):
        pid = df_ppt['id'].unique()[p]
        df_p = df_ppt.loc[df_ppt['id'] == pid]

        for r in range(n_rooms):
            df_pr = df_p.loc[df_p['room'] == r]
            counts = np.zeros((n_arms, n_outcomes), dtype=int)

            ## fill in counts with the actual counts from the participant's history up to init_t
            for t in range(init_t):
                row_df = df_pr.loc[df_pr['trial'] == t]
                if not row_df['terminated'].values[0]:
                    actual_action = row_df['action'].values[0]
                    actual_outcome =row_df['outcome'].values[0]
                    counts[actual_action, actual_outcome] += 1
                
                    ## since we're not simulating the agent for these trials, fill with nans
                    actual_action = n_arms
                    actual_outcome = np.nan
                    Q_a0 = np.nan
                    p_a0 = np.nan
                    chose_a0 = np.nan
                    Q_a1 = np.nan
                    p_a1 = np.nan
                    chose_a1 = np.nan
                    if n_arms > 2:
                        Q_a2 = np.nan
                        p_a2 = np.nan
                        chose_a2 = np.nan
                    current_emp = np.nan
                    row = {
                        'id': pid, 'room': r, 'trial': t, 'ell': ell,
                        'chose_a0': chose_a0, 'chose_a1': chose_a1,
                        'p_choice_a0': p_a0, 'p_choice_a1': p_a1,
                        'current_emp': current_emp,
                        'Q_a0': Q_a0, 'Q_a1': Q_a1,
                        'Q_a2': Q_a2 if n_arms > 2 else np.nan,
                        'p_a2': p_a2 if n_arms > 2 else np.nan,
                        'chose_a2': chose_a2 if n_arms > 2 else np.nan,
                        'Q_terminate': np.nan if not termination_arm else np.nan,
                        'p_terminate': np.nan if not termination_arm else np.nan,
                        # 'p_repeat_choice': np.nan if prev_action is None else probs[prev_action],
                    }
                    records.append(row)
                else:
                    break

            last_action = np.nan
            for t in range(init_t, n_trials):
                row_df = df_pr.loc[df_pr['trial'] == t]
                if not row_df.empty:
                    h = (n_trials - t) if horizon is None else min(horizon, n_trials - t)

                    Q = agent.Q(counts, h)[0]

                    max_Q = np.nanmax(Q)
                    best_arms = np.where(Q == max_Q)[0]
                    action = int(np.random.choice(best_arms)) if len(best_arms) > 1 else int(best_arms[0])
                    probs = _softmax(Q * beta)

                    ## calculate current emp
                    current_emp = agent.leaf_value(counts)[0]

                    if row_df['terminated'].values[0]:
                        terminated = True
                        actual_action = n_arms
                        actual_outcome = np.nan
                        Q_a0 = np.nan
                        p_a0 = np.nan
                        chose_a0 = np.nan
                        Q_a1 = np.nan
                        p_a1 = np.nan
                        chose_a1 = np.nan
                        chose_least_sampled = np.nan
                        p_chose_least_sampled = np.nan
                        repeat_choice = np.nan
                        p_repeat_choice = np.nan
                        if n_arms > 2:
                            Q_a2 = np.nan
                            p_a2 = np.nan
                            chose_a2 = np.nan
                    else:
                        terminated=False

                        ## yoked
                        # actual_action = row_df['action'].values[0]
                        # actual_outcome = row_df['outcome'].values[0]

                        ## unyoked
                        actual_action = action
                        trueT = row_df['trueT'].values[0]
                        if actual_action < n_arms:
                            actual_outcome = int(np.random.choice(n_outcomes, p=trueT[action]))
                        else:
                            actual_outcome = np.nan ## terminated


                        ## some useful measures for comparing with humans
                        least_sampled_counts = np.min(counts.sum(axis=1))
                        most_sampled_counts = np.max(counts.sum(axis=1))
                        chose_least_sampled = action in np.where(counts.sum(axis=1) == least_sampled_counts)[0]
                        p_chose_least_sampled = probs[np.where(counts.sum(axis=1) == least_sampled_counts)[0]].max()
                        if t>0:
                            repeat_choice = action == last_action
                            p_repeat_choice = probs[last_action] if not np.isnan(last_action) else np.nan
                        else:
                            repeat_choice = np.nan
                            p_repeat_choice = np.nan
                        last_action = actual_action ## i.e. see if the agent repeats what the participant did

                        ## update counts for next trial
                        if actual_outcome is not np.nan:
                            counts[actual_action, actual_outcome] += 1

                        ## counts post diff - i.e. diff between the two arms
                        if n_arms == 2:
                            counts_post_diff = np.abs(counts[0].sum() - counts[1].sum())

                        ### map onto each of a0, a1 etc.

                        ## a0
                        if df_ppt.loc[(df_ppt['id'] == pid) & (df_ppt['room'] == r) & (df_ppt['trial'] == t), 'a0'].values[0] == 'blue':
                            Q_a0 = Q[0]
                            p_a0 = probs[0]
                            chose_a0 = action == 0
                        elif df_ppt.loc[(df_ppt['id'] == pid) & (df_ppt['room'] == r) & (df_ppt['trial'] == t), 'a0'].values[0] == 'red':
                            Q_a0 = Q[1]
                            p_a0 = probs[1]
                            chose_a0 = action == 1
                        elif df_ppt.loc[(df_ppt['id'] == pid) & (df_ppt['room'] == r) & (df_ppt['trial'] == t), 'a0'].values[0] == 'green':
                            Q_a0 = Q[2]
                            p_a0 = probs[2]
                            chose_a0 = action == 2

                        ## a1
                        if df_ppt.loc[(df_ppt['id'] == pid) & (df_ppt['room'] == r) & (df_ppt['trial'] == t), 'a1'].values[0] == 'blue':
                            Q_a1 = Q[0]
                            p_a1 = probs[0]
                            chose_a1 = action == 0
                        elif df_ppt.loc[(df_ppt['id'] == pid) & (df_ppt['room'] == r) & (df_ppt['trial'] == t), 'a1'].values[0] == 'red':
                            Q_a1 = Q[1]
                            p_a1 = probs[1]
                            chose_a1 = action == 1
                        elif df_ppt.loc[(df_ppt['id'] == pid) & (df_ppt['room'] == r) & (df_ppt['trial'] == t), 'a1'].values[0] == 'green':
                            Q_a1 = Q[2]
                            p_a1 = probs[2]
                            chose_a1 = action == 2

                        ## a2
                        if n_arms ==3:
                            if df_ppt.loc[(df_ppt['id'] == pid) & (df_ppt['room'] == r) & (df_ppt['trial'] == t), 'a2'].values[0] == 'blue':
                                Q_a2 = Q[0]
                                p_a2 = probs[0]
                                chose_a2 = action == 0
                            elif df_ppt.loc[(df_ppt['id'] == pid) & (df_ppt['room'] == r) & (df_ppt['trial'] == t), 'a2'].values[0] == 'red':
                                Q_a2 = Q[1]
                                p_a2 = probs[1]
                                chose_a2 = action == 1
                            elif df_ppt.loc[(df_ppt['id'] == pid) & (df_ppt['room'] == r) & (df_ppt['trial'] == t), 'a2'].values[0] == 'green':
                                Q_a2 = Q[2]
                                p_a2 = probs[2]
                                chose_a2 = action == 2

                        
                    
                    ## record the row
                    row = {
                        'id': pid, 'room': r, 'trial': t, 'ell': ell,
                        'chose_a0': chose_a0, 'chose_a1': chose_a1,
                        'p_choice_a0': p_a0, 'p_choice_a1': p_a1,
                        'current_emp': current_emp,
                        'Q_a0': Q_a0, 'Q_a1': Q_a1,
                        'chose_a2': chose_a2 if n_arms > 2 else np.nan,
                        'p_choice_a2': p_a2 if n_arms > 2 else np.nan,
                        'Q_a2': Q_a2 if n_arms > 2 else np.nan,
                        'chose_least_sampled': chose_least_sampled,
                        'p_chose_least_sampled': p_chose_least_sampled,
                        'repeat_choice': repeat_choice,
                        'p_repeat_choice': p_repeat_choice,
                        'emp_counts_post_diff': counts_post_diff if n_arms == 2 else np.nan,
                    }
                    if termination_arm:
                        row['Q_terminate'] = Q[-1]
                        row['p_terminate'] = probs[-1]
                    records.append(row)

                    if terminated:
                        break
                else:
                    break
        pbar.update(1) if verbose else None

    df_ell = pd.DataFrame.from_records(records)


    ## merge

        # ### concat

    # ## ensure all columns are present
    for col in df_ell.columns:
        if col not in df_ppt.columns:
            df_ppt[col] = np.nan
    df_ppt['ell'] = 'human'
    df_ppt['agent'] = 'human'
    df_ell.loc[df_ell['ell'].isnull(), 'agent'] = 'info'
    df_ell.loc[~df_ell['ell'].isnull(), 'agent'] = 'emp'
    df_full = pd.concat([df_ppt, df_ell], ignore_index=True, sort=False)


    
    # df_ell = df_ell.rename(columns={'chose_a0': 'ell'+str(ell)+'_chose_a0', 'chose_a1': 'ell'+str(ell)+'_chose_a1', 
    #                                 'chose_a2': 'ell'+str(ell)+'_chose_a2' if n_arms > 2 else np.nan,
    #                                 'p_choice_a0': 'ell'+str(ell)+'_p_choice_a0', 'p_choice_a1': 'ell'+str(ell)+'_p_choice_a1',
    #                                 'p_choice_a2': 'ell'+str(ell)+'_p_choice_a2' if n_arms > 2 else np.nan,
    #                                 'Q_a0': 'ell'+str(ell)+'_Q_a0', 'Q_a1': 'ell'+str(ell)+'_Q_a1', 
    #                                 'Q_a2': 'ell'+str(ell)+'_Q_a2' if n_arms > 2 else np.nan,
    #                                 'current_emp': 'ell'+str(ell)+'_current_emp',
    #                                 'Q_terminate': 'ell'+str(ell)+'_Q_terminate', 'p_terminate': 'ell'+str(ell)+'_p_terminate'})
    # df_ell = df_ell.rename(columns={'chose_a0': 'ell_chose_a0', 'chose_a1': 'ell_chose_a1', 
    #                                 'chose_a2': 'ell_chose_a2' if n_arms > 2 else np.nan,
    #                                 'p_choice_a0': 'ell_p_choice_a0', 'p_choice_a1': 'ell_p_choice_a1',
    #                                 'p_choice_a2': 'ell_p_choice_a2' if n_arms > 2 else np.nan,
    #                                 'Q_a0': 'ell_Q_a0', 'Q_a1': 'ell_Q_a1', 
    #                                 'Q_a2': 'ell_Q_a2' if n_arms > 2 else np.nan,
    #                                 'current_emp': 'ell_current_emp',
    #                                 'Q_terminate': 'ell_Q_terminate', 'p_terminate': 'ell_p_terminate'})
    # df_full = df_ppt.merge(df_ell, on=['id', 'room', 'trial'], how='left')
    return df_full
    

## generate a single synthetic dataset, i.e. an ell agent acting in its own emp bandit env
def gen_arms(n_arms, n_outcomes, n_trials, n_rooms, alpha, ell, cost, horizon, termination_arm=True, diag_histories=None, n_subseq_trials=1, beta=1.0, greedy =False, seed=None, agent_alpha=None):
    """Generate synthetic data from an agent in its own emp bandit env.

    `alpha` is the Dirichlet concentration the bandits are drawn from;
    `agent_alpha` the one the agent makes its posterior inferences with
    (default: `alpha`, i.e. the agent knows the true prior).
    """
    if agent_alpha is None:
        agent_alpha = alpha

    ## emp agent at this ell, or info-seeking agent if ell is None (NB: the info agent here is cost-free)
    agent = make_agent(n_arms, n_outcomes, agent_alpha, ell, termination_arm,
                       cost=cost if ell is not None else 0.0)

    ## define ell_1 agent for scoring expected p(reward)
    ell_1_agent = make_agent(n_arms, n_outcomes, alpha, 1.0, termination_arm, cost)
    
    ## init data
    sim_out = defaultdict(list)
    
    ## loop through bandit envs
    for r in range(n_rooms):

        
        ## if full expt, initialise counts to 0 and play the whole room
        counts = np.zeros((n_arms, n_outcomes), dtype=int)
        if diag_histories is None:
            history_0 = ()
            t0 = 0
            n_trials_in_room = n_trials
            p_matrix = None

        ## if preset histories, seed the belief with one of the diagnostic histories
        else:
            history_0 = diag_histories[r % len(diag_histories)]
            for (a_obs, o_obs), c in history_0:
                counts[a_obs, o_obs] += c
            t0 = int(counts.sum())
            n_trials_in_room = min(n_subseq_trials, n_trials - t0)
            if n_trials_in_room < 1:
                raise ValueError(
                    f'preset history of length {t0} leaves no room for '
                    f'{n_subseq_trials} subsequent trials within n_trials={n_trials}'
                )
            
            ## true env needs to be consistent with the preset history - i.e. posterior draw from the prior, conditioned on the preset history
            prior = np.full((n_arms, n_outcomes), float(alpha))
            prior += counts
            p_matrix = np.zeros((n_arms, n_outcomes))
            for a in range(n_arms):
                p_matrix[a] = np.random.dirichlet(prior[a])

        ## fresh initialisation of env
        env = make_emp_env(n_arms=n_arms, n_outcomes=n_outcomes, n_trials=n_trials,
                        alpha=alpha, ell=ell, termination_arm=termination_arm, p_matrix=p_matrix,
                        seed=seed)
        env.reset()

        ## loop through trials
        for i in range(n_trials_in_room):
            t = t0 + i

            ## compute Q 
            h = (n_trials - t) if horizon is None else min(horizon, n_trials - t)
            Q = agent.Q(counts, h)[0]
            probs = _softmax(Q*beta)

            ## select action
            if greedy:
                max_Q = np.nanmax(Q)
                best_arms = np.where(Q == max_Q)[0]
                if len(best_arms) > 1:
                    action = int(np.random.choice(best_arms))
                else:
                    action = int(best_arms[0])
            else: #prob matching
                action = int(np.random.choice(len(probs), p=probs))
            (_, outcome), _, terminated, truncated, _ = env.step(action)

            ## calculate max counts fraction - i.e. the action that has been sampled the most, divided by total samples
            max_counts_fraction = np.max(counts.sum(axis=1)) / np.sum(counts) if np.sum(counts) > 0 else 0.0

            ## some useful measures for comparing with humans
            least_sampled_counts = np.min(counts.sum(axis=1))
            most_sampled_counts = np.max(counts.sum(axis=1))
            chose_least_sampled = action in np.where(counts.sum(axis=1) == least_sampled_counts)[0]
            p_chose_least_sampled = probs[np.where(counts.sum(axis=1) == least_sampled_counts)[0]].max()
            if i>0:
                repeat_choice = action == last_action
                p_repeat_choice = probs[last_action] if not np.isnan(last_action) else np.nan
            else:
                repeat_choice = np.nan
                p_repeat_choice = np.nan
            last_action = action


            ## save
            sim_out['room'].append(r)
            sim_out['trial'].append(t)
            sim_out['history_0'].append(repr(history_0))
            sim_out['action'].append(action)
            sim_out['outcome'].append(outcome)
            sim_out['terminated'].append(action == n_arms if termination_arm else False)
            sim_out['counts_array'].append(counts.copy())
            sim_out['max_counts_fraction'].append(max_counts_fraction)
            sim_out['chose_least_sampled'].append(chose_least_sampled)
            sim_out['p_chose_least_sampled'].append(p_chose_least_sampled)
            sim_out['repeat_choice'].append(repeat_choice)
            sim_out['p_repeat_choice'].append(p_repeat_choice)
            for a in range(n_arms):
                sim_out[f'Q_{a}'].append(Q[a])
                sim_out[f'p_{a}'].append(probs[a])
            if termination_arm:
                sim_out['Q_terminate'].append(Q[-1])
                sim_out['p_terminate'].append(probs[-1])

            ## update counts if no termination
            if action != n_arms:
                counts[action, outcome] += 1

            ## counts post diff - i.e. diff between the two arms
            if n_arms == 2:
                counts_post_diff = np.abs(counts[0].sum() - counts[1].sum())
            else:
                counts_post_diff = np.nan
            sim_out['counts_post_diff'].append(counts_post_diff)

            ## score on current probability of reward - i.e. emp_1
            ell_1 = ell_1_agent.leaf_value(counts)[0]
            sim_out['ell_1'].append(ell_1)

            ## but, terminate if the agent chose the termination arm
            if terminated or truncated:
                break

    
    ## add info to dict about params
    sim_out['gen_ell'] = [ell] * len(sim_out['room'])
    sim_out['gen_horizon'] = [horizon] * len(sim_out['room'])
    sim_out['gen_beta'] = [beta] * len(sim_out['room'])
    sim_out['gen_agent_alpha'] = [agent_alpha] * len(sim_out['room'])

    return sim_out


## generate a single synthetic dataset for the rooms task, i.e. an ell agent choosing between n_AFC belief states
def gen_rooms(n_arms, n_outcomes, n_trials, n_rooms, alpha, ell, cost, horizon=None, termination_arm=True, diag_histories=None, beta=1.0, greedy=False, seed=None, agent_alpha=None, diag_known=None):
    """Generate synthetic data from an agent choosing between preset belief states.

    Each of the `n_rooms` choices is between one tuple of `diag_histories`, with
    p(r|ell) = softmax_r(Emp_ell(h_r) * beta) -- the leaf value of each room's
    belief state, as in `_diag_model_row`. `n_trials` and `horizon` are unused,
    and kept only so the signature mirrors `gen_arms`. `agent_alpha` is the
    concentration the agent infers with, as in `gen_arms` (default: `alpha`).

    `diag_known` parallels `diag_histories`: per tuple, which rooms are KNOWN
    (true transitions given; the history is then the room's 0/1 support matrix,
    see `known_room_states`). None means every room is observed. Saved as
    `room_known_{k}`, with `t_{k}` = NaN for known rooms.
    """
    if agent_alpha is None:
        agent_alpha = alpha

    ## emp agent at this ell, or info-seeking agent if ell is None 
    agent = make_agent(n_arms, n_outcomes, agent_alpha, ell, termination_arm,
                       cost=cost if ell is not None else 0.0) #(NB: the info agent here is cost-free)

    ## define ell_1 agent for scoring expected p(reward)
    ell_1_agent = make_agent(n_arms, n_outcomes, alpha, 1.0, termination_arm, cost)

    ## init data
    sim_out = defaultdict(list)

    ## loop through choices, each between one diagnostic tuple of histories
    for r in range(n_rooms):

        ## seed each room's belief with its preset history
        histories = diag_histories[r % len(diag_histories)]
        known = ((False,) * len(histories) if diag_known is None
                 else tuple(diag_known[r % len(diag_known)]))
        counts_array = np.zeros((len(histories), n_arms, n_outcomes), dtype=int)
        for k, history_k in enumerate(histories):
            for (a_obs, o_obs), c in history_k:
                counts_array[k, a_obs, o_obs] += c

        ## compute Q = emp of each room's belief state
        Q = np.array([agent.leaf_value(C, known=kn)[0] for C, kn in zip(counts_array, known)])
        probs = _softmax(Q*beta)

        ## select room
        if greedy:
            max_Q = np.nanmax(Q)
            best_rooms = np.where(Q == max_Q)[0]
            if len(best_rooms) > 1:
                action = int(np.random.choice(best_rooms))
            else:
                action = int(best_rooms[0])
        else: #prob matching
            action = int(np.random.choice(len(probs), p=probs))

        ## save
        sim_out['room'].append(r)
        sim_out['trial'].append(0)
        sim_out['action'].append(action)
        for k, history_k in enumerate(histories):
            sim_out[f'room_history_{k}'].append(repr(history_k))
            sim_out[f'room_known_{k}'].append(bool(known[k]))
            sim_out[f't_{k}'].append(np.nan if known[k] else int(counts_array[k].sum()))
            sim_out[f'Q_{k}'].append(Q[k])
            sim_out[f'p_{k}'].append(probs[k])

        ## score chosen room on current probability of reward - i.e. emp_1
        ell_1 = ell_1_agent.leaf_value(counts_array[action], known=known[action])[0]
        sim_out['ell_1'].append(ell_1)

    ## add info to dict about params
    sim_out['gen_ell'] = [ell] * len(sim_out['room'])
    sim_out['gen_horizon'] = [horizon] * len(sim_out['room'])
    sim_out['gen_beta'] = [beta] * len(sim_out['room'])
    sim_out['gen_agent_alpha'] = [agent_alpha] * len(sim_out['room'])

    return sim_out


def enumerate_curves(n_arms, n_outcomes, n_trials, alphas = [0.1],
                     termination_arm=True, beta=1,
                     horizons = None,
                     ell_lo=0.001, ell_hi=100,
                     n_ell_samples=50,
                     costs=(0.0,),init_t=0, normalise_q=False, ells=None, ell_w0s=None):
    """Q / softmax-prob curves over ell for canonical histories.

    - enumerate ALL canonical histories at all trials,
      sampling `n_ell_samples` log-spaced ells in `[ell_lo, ell_hi]` for each.
      Coarse but exhaustive picture of how Q/p vary with ell.
      `ells` overrides that grid, e.g. with the diagnosticity's (`_diag_ell_grid`),
      and `ell_w0s` its prior weights for the emp normaliser, so `normalise_q`
      uses the same range as the diagnosticity run.

    Each curve is produced by one belief agent (`EmpAgent`) per value in
    `alphas` (the agent knows its Dirichlet concentration); the `alpha` column
    holds the value. Each also emits the info-seeking columns `info_*`, computed
    by an `InfoSeekingAgent` with the same alpha.

    `skip_t0` (default True): drop the t=0 (empty `init`) history. There the
    agent has observed nothing and so has equal preference over the actions --
    uninteresting, and the costliest to sweep since its remaining horizon is
    largest. Set False to include it.

    SAMPLING COST: `ks` is a list of cost fractions to sweep; the whole curve
    enumeration is repeated for each `k` and stacked into one DataFrame with `k`
    (and the resulting per-row `cost`) as columns. For a given `k`, each arm pull
    is penalised by `c = k * (max achievable emp for this alpha, ell)`, paid
    recursively on every pull over the horizon (see `EmpAgent.Q`); the
    terminate action is free and the info-seeking columns stay cost-free.

    `normalise_q`: None, or a `leaf_q_bounds` mode for the emp values (Q and
    current_emp), with its own cost. 'prior' maps onto a single range --
    the prior-weighted means of the per-ell min and max leaf values -- shared by every ell,
    and info values onto their own min-max leaf range; 'analytic' maps each ell onto [0, 1] with its own analytic
    min and max; 'analytic_max' divides every ell by K, the largest analytic max. In the analytic modes, info values
    are left as they are, already normalised by the empty prior's variance.

    Returns a long-format DataFrame with one row per (history_str, t, ell,
    agent), columns: alpha, Q_0, Q_1, ..., Q_terminate (if
    applicable), p_0, p_1, ..., p_terminate, and matching info_* columns.
    Every ell is solved in one traversal. Each alpha's agents (one pair per cost)
    share their memo across histories and horizons, and are freed before the
    next alpha, so peak memory is one alpha's memo rather than the whole sweep's.
    """

    ## generate all canonical histories for the given (n_arms, n_outcomes, n_trials)
    states = canonical_states(n_arms, n_outcomes, n_trials)
    states_by_t_and_h = {(int(t), hs): C for (t, C, _, hs, _) in states}
    
    ## if no horizon, set to full horizon
    if horizons is None:
        horizons = [n_trials]

    ## define tasks: i.e. sweep all canonical histories with the predefined ell range
    sweep_tasks = [(int(t), history_str, ell_lo, ell_hi)
                    for (t, _, _, history_str, _) in states]
    # if skip_t0: ## skip first trial (uninteresting + costly)
    #     sweep_tasks = [task for task in sweep_tasks if task[0] != 0]
    sweep_tasks = [task for task in sweep_tasks if task[0] >= init_t] ## skip first init_t trials (uninteresting + costly)

    ### cost info

    ## sampling costs to sweep
    costs = [costs] if np.isscalar(costs) else list(costs)

    ## sampled ells, shared by every history
    sample_ells = (np.logspace(np.log10(ell_lo), np.log10(ell_hi), n_ell_samples)
                   if ells is None else np.asarray(ells, dtype=float))

    ## their lognormal prior weights, for the emp normaliser
    sample_w0s = ell_weights(np.log(sample_ells), log_ell_prior()[0]) if ell_w0s is None else ell_w0s

    ## big loop
    rows = []
    for alpha in alphas:

        ## create agents for this alpha: (emp for every sampled ell at once; info-seeker), for each cost
        agents = {}
        for c in {float(k) for k in costs} | {0.0}:
            emp_bounds, info_bounds = (leaf_q_bounds(n_arms, n_outcomes, n_trials, alpha, c, sample_ells, sample_w0s, mode=normalise_q)
                                       if normalise_q else (None, None))
            agents[c] = (make_agent(n_arms, n_outcomes, alpha, None, termination_arm, cost=c, q_bounds=info_bounds), # info-seeker
                         make_agent(n_arms, n_outcomes, alpha, sample_ells, termination_arm, cost=c, q_bounds=emp_bounds)) # emp
        
        ## plus cost-free ones for the *_cost_free columns
        info_agent_cost_free, emp_agent_cost_free = agents[0.0]

        for horizon in horizons:
            for i in tqdm(range(len(sweep_tasks)), desc=f"Enumerating curves (alpha={alpha})"):
                t, history_str, _, _ = sweep_tasks[i]
                counts_array = states_by_t_and_h[(t, history_str)]
                h_remaining = int(np.min([horizon, n_trials - t]))

                ## get LML of history
                LML = info_agent_cost_free.marginal_likelihood(counts_array)

                ## get info-seeker's current MSE, and each ell agent's current emp (no cost)
                current_info_cost_free = info_agent_cost_free.leaf_value(counts_array)[0]
                current_emps_cost_free = emp_agent_cost_free.leaf_value(counts_array)

                ## loop through costs
                for cost in costs:
                    info_agent, emp_agent = agents[float(cost)]

                    ## emp of current belief state for each ell agent
                    current_emps = emp_agent.leaf_value(counts_array)
                    
                    ## get info-seeker's current MSE
                    current_info = info_agent.leaf_value(counts_array)[0]


                    ### Q values

                    ## empowerment agents: one row of Q per ell
                    Qs = emp_agent.Q(counts_array, h_remaining)

                    ## info-seeking agent (not parameterised by ell)
                    Q_info = info_agent.Q(counts_array, h_remaining)[0]
                    info_best_a = int(np.argmax(Q_info))
                    info_probs = _softmax(Q_info * beta)

                    ## save data
                    for ei in range(len(sample_ells)):
                        e = sample_ells[ei]
                        Q = Qs[ei]
                        probs = _softmax(Q * beta)
                        row = {'alpha': alpha,
                            'horizon': horizon, 'history_str': history_str, 't': t, 'ell': e, 
                            'current_emp': current_emps[ei], 'current_info': current_info,
                            'current_emp_cost_free': current_emps_cost_free[ei], 'current_info_cost_free': current_info_cost_free,
                            'cost': cost, 'beta': beta, 'normalise_q': normalise_q,
                            'LML': LML,
                            'info_best_a': info_best_a}
                        for a in range(n_arms):
                            row[f'Q_{a}'] = Q[a]
                            row[f'p_{a}'] = probs[a]
                            row[f'Q_info_{a}'] = Q_info[a]
                            row[f'info_p_{a}'] = info_probs[a]
                        if termination_arm:
                            row['Q_terminate'] = Q[-1]
                            row['p_terminate'] = probs[-1]
                            row['Q_info_terminate'] = Q_info[-1]
                            row['info_p_terminate'] = info_probs[-1]
                        rows.append(row)

    return pd.DataFrame(rows)


### Diagnosticity of an observation history: I(A; ell | h) - How much does observing the chosen action tell us about the agent's ell?

## prior over log ell: N(0, 2) (mean, variance) for 'emp', truncated to each
## split type's slice of log ell (see `emp_ell_bounds`) -- the same prior
## parameter recovery samples generative ells from
LOG_ELL_PRIOR = (0.0, np.sqrt(2.0))

## prior over beta for the grid fits: N(0, 10) (mean, variance) truncated to
## beta > 0, i.e. half-normal with sd sqrt(10); stored as (loc, scale) for scipy
BETA_PRIOR = (0.0, np.sqrt(10.0))
ELL_PRIORS = ('lognormal', 'loguniform')


def log_ell_prior(emp_type='emp', log_ell_bounds=None, prior='lognormal'):
    """The frozen scipy prior over log ell for `emp_type`, and its (lo, hi) support.

    Both priors live on `emp_type`'s slice of `log_ell_bounds`:
      - 'lognormal' (default): N(LOG_ELL_PRIOR) truncated to the slice -- the full
        normal (i.e. ell lognormal) for 'emp' with no bounds, its lower / upper
        half for 'emp_lo' / 'emp_hi'. Open sides come back as +/-inf.
      - 'loguniform': uniform over the slice, so it needs finite bounds.
    """
    lo, hi = emp_ell_bounds(emp_type, log_ell_bounds)
    if prior == 'lognormal':
        loc, scale = LOG_ELL_PRIOR
        return truncnorm((lo - loc) / scale, (hi - loc) / scale, loc=loc, scale=scale), (lo, hi)
    if prior == 'loguniform':
        if not np.isfinite([lo, hi]).all():
            raise ValueError(f"prior='loguniform' needs finite log_ell_bounds, got {log_ell_bounds!r}")
        return uniform(loc=lo, scale=hi - lo), (lo, hi)
    raise ValueError(f"prior must be one of {ELL_PRIORS}, got {prior!r}")


## generate samples
def ell_prior_samples(n_samples=200, emp_type='emp', log_ell_bounds=None, prior='lognormal'):
    """Grid of ells over the prior (`log_ell_prior`), with the weight each carries.

    The ells are evenly spaced in log ell over the prior's support -- open
    sides stopping at +/- 4 sd -- and each is weighted by the prior mass of
    its log-ell cell (see `ell_weights`).

    Returns (ells, weights), weights normalised to sum to 1.
    """
    n_samples = int(n_samples)

    ## get the prior distr, with a finite support for the grid
    dist, (lo, hi) = log_ell_prior(emp_type, log_ell_bounds, prior)
    loc, scale = LOG_ELL_PRIOR
    lo, hi = max(lo, loc - 4 * scale), min(hi, loc + 4 * scale)

    ## evenly spaced in log ell, weighted by prior mass of each cell
    log_ells = np.linspace(lo, hi, n_samples)
    weights = ell_weights(log_ells, dist)
    return np.exp(log_ells), weights


## one shared ell grid for several emp models, e.g. emp_lo / emp_1 / emp_hi
def model_ell_grid(n_samples=200, emp_types=('emp',), log_ell_bounds=None, prior='lognormal'):
    """Shared ell grid for several emp models, with each model's prior weights on it.

    Each type in `emp_types` contributes its own `ell_prior_samples` grid --
    except 'emp_1', which is the single point ell=1 -- and the grids are
    concatenated, so one memoised agent over the result serves every model, and
    each model's `mi_{m}` matches `target='ell'` with `emp_type=m`. The cost is
    the total grid size, n_samples per open type.

    Returns (ells, {emp_type: weights}), each weight vector over the full grid,
    zero outside that type's block and summing to 1 -- the `ell_w0s` dict that
    `_diag_model_row` takes.
    """
    if len(set(emp_types)) != len(emp_types):
        raise ValueError(f"emp_types must be distinct, got {emp_types!r}")
    grids = [(np.ones(1), np.ones(1)) if m == 'emp_1'
             else ell_prior_samples(n_samples, emp_type=m, log_ell_bounds=log_ell_bounds, prior=prior)
             for m in emp_types]
    ells = np.concatenate([e for e, _ in grids])

    ## pad each type's weights with zeros onto the shared grid
    weights, start = {}, 0
    for m, (e, w) in zip(emp_types, grids):
        weights[m] = np.zeros(len(ells))
        weights[m][start:start + len(e)] = w
        start += len(e)
    return ells, weights


## (normalised) prior weights for a grid of log ells
def ell_weights(log_ells, dist):
    """Prior mass of each cell on an evenly spaced grid in log ell.

    `dist` is the prior over log ell, so a cell's mass is its density times the
    cell width, which is common to every cell and cancels on normalising.
    """
    log_pi = dist.logpdf(log_ells)
    log_pi -= scipy.special.logsumexp(log_pi) # normalise
    return np.exp(log_pi)

## quick helper for computing H(p) = -sum p log p
def _neg_p_log_p(p):
    p = np.asarray(p, dtype=float)
    return -np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0), axis=-1)


def _top2_gap(V):
    """Top-two gap along the last axis of an (..., A) array, as a flat array.

    The margin behind every hard argmax in this module. In Q units it is what
    `beta` multiplies to set the choice odds; in probability units log(top1/top2)
    plays the same role. Zero when there is only one action.
    """
    V = np.atleast_2d(np.asarray(V, dtype=float))
    if V.shape[-1] < 2:
        return np.zeros(V.shape[0])
    S = np.sort(V, axis=-1)
    return S[..., -1] - S[..., -2]



def _mi_from_step(P, ell_w0s):
    P = np.asarray(P, dtype=float)
    
    ## dummy if info
    if ell_w0s is None:
        ell_w0s = np.array([1.0], dtype=float)
        info_seeker = True
    else:
        info_seeker = False
    H_ell = float(-np.sum(ell_w0s * np.log(ell_w0s + 1e-12)))
    
    ## or, H(ell|h) = log M for M equal-weight samples
    # H_ell = float(np.log(P.shape[0]))
    
    ## p(ell_m|h,a) = p(a|h,ell_m) p(ell_m) / sum_m' p(a|h,ell_m')p(ell_m') NB no need for p(ell_m) because the samples are equal weight
    col = (P * ell_w0s[:, None]).sum(axis=0, keepdims=True) # normalise each column
    P_post = np.divide(P * ell_w0s[:, None], col, out=np.zeros_like(P), where=col > 0)

    ## p(a|h) = sum_m p(a|h,ell_m) p(ell_m|h)
    p_marg = np.sum(P * ell_w0s[:, None], axis=0)

    ## E_a[H(ell|h,a)] = sum_a p(a|h) H(ell|h,a) 
    H_ell_cond = float(p_marg @ _neg_p_log_p(P_post.T)) # transpose puts ell on the last axis for `_neg_p_log_p`. See docstring.

    mi = max(H_ell - H_ell_cond, 0.0)

    return H_ell, H_ell_cond, mi, p_marg


def _mi_from_sequences(agent, counts_array, t, n_trials, horizon, beta, ell_w0s=None):
    """(H_ell, H_ell_cond, mi) from every (action, outcome) sequence that can follow h.

    The multi-step counterpart to `_mi_from_step`: how much the remaining
    h_remaining = min(horizon, n_trials - t) choices, and their outcomes, reveal about ell,

        I(seq; ell | h) = H(ell|h) - sum_seq p(seq|h) H(ell|h,seq).

    `agent` is the emp agent over the ell grid whose prior weights are `ell_w0s`.
    Step k of a sequence plans with the receding horizon min(horizon, n_trials - t - k),
    as in `gen_arms`. Every sequence is enumerated, so time and memory grow as
    (n_arms * n_outcomes) ** h_remaining.
    """
    log_seq_Ps = _log_seq_probs(agent, counts_array, t, n_trials, horizon, beta)
    return _mi_from_log_seq(log_seq_Ps, ell_w0s)


def _log_seq_probs(agent, counts_array, t, n_trials, horizon, beta):
    """log p(seq|h,ell) for every (action, outcome) sequence that can follow h: (n_seqs, n_ell).

    The policy half of `_mi_from_sequences`, split out so several priors over
    the same agent's ells (the emp sub-models of `_diag_model_row`) can share it.
    """
    n_arms, n_outcomes = agent.n_arms, agent.n_outcomes
    h_remaining = int(min(horizon, n_trials - t))

    ## every sequence of h_remaining (action, outcome) steps, or fewer if it terminates
    seqs = ao_sequences(n_arms, n_outcomes, h_remaining, termination_arm=agent.termination_arm)
    n_seqs = len(seqs)

    ## log p(seq|h,ell) for every sequence, all ells at once: (n_seqs, n_ell), sized on the first policy
    log_seq_Ps = None
    for s, seq in enumerate(seqs):

        ## start from current history counts
        seq_counts = np.array(counts_array, dtype=np.int64)

        ## get choice probs for the rest of the sequence
        for subseq_t, (at, ot) in enumerate(seq):

            ## log p(a|h,ell) for every ell (retrieved from the agent's memo)
            logP = agent.log_policy(seq_counts, min(horizon, n_trials - t - subseq_t), beta)
            if log_seq_Ps is None:
                log_seq_Ps = np.zeros((n_seqs, logP.shape[0]))
            log_seq_Ps[s] += logP[:, at]

            ## outcome only relevant if no termination
            if at < n_arms:

                ## get probability of outcome under this arm (same for every ell)
                log_seq_Ps[s] += np.log(agent.predictive(seq_counts)[at, ot])

                ## update counts with the next action/outcome
                seq_counts[at, ot] += 1

            else:
                ## terminate action has no outcome, so this should be the end of the sequence
                pass

    return log_seq_Ps


def _mi_from_log_seq(log_seq_Ps, ell_w0s=None):
    """(H_ell, H_ell_cond, mi, p(seq|h)) from `_log_seq_probs` output and prior weights.

    `ell_w0s=None` is the info agent: a single dummy ell with weight 1. Zero
    weights are exact -- those ells drop out of the marginal and the posterior.
    """
    ell_w0s = np.ones(1) if ell_w0s is None else np.asarray(ell_w0s, dtype=float)
    with np.errstate(divide='ignore'):
        ell_log_w0s = np.log(ell_w0s)

    ## entropy of prior weights: H(ell|h) = -sum_g w_0^g log w_0^g
    H_ell = float(_neg_p_log_p(ell_w0s))

    ## marginal over sequences: p(seq|h) = \sum_g w_0^g p(seq|h,ell_g)
    log_seq_marg = logsumexp(log_seq_Ps + ell_log_w0s[None, :], axis=1)

    ## posterior weights: p(ell|h,seq) \propto w_0^g p(seq|h,ell_g)
    w_post_log = log_seq_Ps + ell_log_w0s[None, :]
    w_post_log -= log_seq_marg[:, None]  #normalised
    w_post = np.exp(w_post_log)

    ## entropy of posterior weights: H(ell|h,seq) = -sum_g p(ell_g|h,seq) log p(ell_g|h,seq)
    H_ell_post = _neg_p_log_p(w_post)

    ## expected posterior entropy: E_seq[H(ell|h,seq)] = sum_seq p(seq|h) H(ell|h,seq)
    H_ell_cond = float(np.exp(log_seq_marg) @ H_ell_post)

    mi = max(H_ell - H_ell_cond, 0.0)
    return H_ell, H_ell_cond, mi, np.exp(log_seq_marg)


def _diag_emp_row(t, counts_array, canon_counts, history_str,
                          ell_samples, n_arms, n_outcomes, n_trials, alpha,
                          termination_arm, horizon, cost, beta,
                          tie_tol=None, agent=None, ell_w0s=None,
                          ):
    """Per-canonical-history diagnosticity row.

    `agent` is the emp agent over `ell_samples`: pass one to share its memo
    across histories (see `_diag_rows`), else a fresh one is built for this row.
    `ell_w0s` are the prior weights on `ell_samples` (from `ell_prior_samples`);
    None means equal weight.

    TIES: a hard argmax makes an ell whose top two Q's differ by 1e-9 look fully
    committed to the winner, and on a symmetric history (`init`, `a0o0:1-a1o0:1`)
    the arms tie to machine precision, so np.argmax hands the whole mass to the
    lowest index -- (1, 0, 0) for a history with no preference at all. So the
    membership is what is counted, not the argmax: an action counts for an ell
    when it is (one of) the BEST actions, i.e. within `tie_tol` of the top Q.
    A permissive and a strict count bracket the truth:

      - `best_a_frac_{a}`     : fraction of ells for which a is AMONG the best,
                                Q_a >= max_Q - tie_tol/beta. Ties credit every
                                tied action, so this does NOT sum to 1 -- a sum
                                above 1 is precisely the signature of ties, and
                                two actions both reading ~1 means the ells are
                                globally indifferent, not split.
      - `best_a_frac_dec_{a}` : fraction for which a is UNIQUELY best, i.e. no
                                other action within tie_tol. `tie_frac` collects
                                the rest, so sum_a best_a_frac_dec_{a} + tie_frac
                                = 1. Use this to select genuine ell-splits.
      - `gap_*`               : the top-two Q gap per ell, raw and scaled by beta.
                                gap*beta is the behaviourally meaningful scale --
                                the winner beats the runner-up exp(gap*beta):1 in
                                a two-way softmax.
      - `p_best_mean`         : E_ell[max_a p(a|h,ell)], a soft decisiveness
                                scalar (1/n_actions when every ell is
                                indifferent, 1 when all are decisive).

    `tie_tol` is in log-odds (beta-scaled) units; default log(3) ~ 1.0986, i.e. the winner must be
    at least 3:1 over the runner-up to count as uniquely best. `tie_tol=0` gives
    exact ties only, recovering the old argmax count except that exactly-tied
    actions now share credit instead of going to the lowest index. Note `mi` is
    ALREADY tie-robust -- built from the softmax policies, near-indifferent ells
    barely move it.

    ROOM SELECTION (`room_selection=True`): the choice is between rooms rather
    than arms. `counts_array` is then an (n_rooms, n_arms, n_outcomes) stack and
    `t`, `canon_counts`, `history_str` are per-room tuples. Each room is valued
    by its leaf empowerment, p(r|h,ell) = softmax_r(Emp_ell(h_r) * beta), so the
    choice is always one step and `horizon` / `n_trials` are unused. The row
    carries per-room `t_{r}`, `history_str_{r}`, `LML_{r}`, `p_marg_{r}` and
    `best_room_frac[_dec]_{r}` (the `best_a_frac` diagnostics, over rooms),
    plus the joined `pair_str`.
    """

    ## determine expt type
    if np.ndim(counts_array) == 3: # a list or stack of (n_arms, n_outcomes) count matrices, one per room
        room_selection = True # choice between rooms
    else:
        room_selection = False # choice between arms

    ### I(A; ell | h) = H(A|h) - E_ell[H(A|h,ell)]

    ## init
    tie_tol = float(np.log(2.0)) if tie_tol is None else float(tie_tol)

    ## room selection is always a one-step choice, so horizon/n_trials don't enter (and t is per-room)
    h_remaining = 1 if room_selection else int(np.min([horizon, n_trials - t]))

    ## grid sampling of ells
    n_ell = len(ell_samples)
    ell_w0s = np.full(n_ell, 1.0 / n_ell) if ell_w0s is None else np.asarray(ell_w0s, dtype=float)

    ## memoised agent over every sampled ell
    if agent is None:
        agent = make_agent(n_arms, n_outcomes, alpha, ell_samples, termination_arm, cost)

    ## Q values for single history - i.e. counts_array is a single (n_arms, n_outcomes) array, not a list of two arrays for a pair of histories
    if not room_selection:
        Qs = agent.Q(counts_array, h_remaining)             # (n_ell, n_actions)

    ## else, compare empowerment of the rooms' histories
    elif room_selection:
        counts_array = np.asarray(counts_array)
        n_AFC = counts_array.shape[0]
        known = [h.startswith(KNOWN_PREFIX) for h in history_str] # known rooms: true transitions given (see `known_room_states`)
        Qs = np.zeros((n_ell, n_AFC))
        for r in range(n_AFC):
            Qs[:, r] = agent.leaf_value(counts_array[r], known=known[r]) ## i.e. Q is given by the empowerment afforded by the room's belief state, for every ell

    ## if just a single action, MI is taken over single step
    if h_remaining == 1:

        ## I(A;ell|h), from p(a|h,ell) for each sampled ell, where a is either the next sample or the chosen room
        if not room_selection:
            P = np.exp(agent.log_policy(counts_array, h_remaining, beta))
        else:
            ## softmax over the rooms, for each ell
            P = _softmax(Qs * beta, axis=1)                 # (n_ell, n_AFC)

        H_ell, H_ell_cond, mi, p_marg = _mi_from_step(P, ell_w0s)

    ## else, need to marginalise over sequences resulting from h
    else:

        ## I(seq;ell|h), exactly over every sequence of the remaining choices
        H_ell, H_ell_cond, mi, p_marg = _mi_from_sequences(agent, counts_array, t, n_trials, horizon, beta, ell_w0s)

    ### which action(s) does the diagnosticity comes from? 
    # near_best = Qs >= Qs.max(axis=1, keepdims=True) - tie_tol / beta
    tol = Qs.max() * 1e-6 
    near_best = Qs >= Qs.max(axis=1, keepdims=True) - tol ## i.e. which actions are among the best
    decisive = near_best.sum(axis=1) == 1 ## i.e. is there just one best action
    frac = near_best.mean(axis=0)
    frac_dec = (near_best & decisive[:, None]).mean(axis=0)

    ## how decisive is that choice? top-two Q gap per ell, scaled by beta.
    gap = _top2_gap(Qs)                                  # >= 0
    gap_beta = gap * beta

    row = {
        'alpha': alpha,
        'horizon': horizon, 'cost': cost, 'beta': beta,
        **({} if room_selection else {'t': t, 'history_str': history_str, 'history': canon_counts}),
        'H_ell': H_ell,
        'H_ell_cond': H_ell_cond,
        'mi': mi,
        'mi_bits': mi / np.log(2.0),
        'n_ell_samples': n_ell,

        ## tie diagnostics
        'tie_tol': tie_tol,
        'tie_frac': float(1.0 - decisive.mean()),
        'gap_mean': float(gap.mean()),
        'gap_median': float(np.median(gap)),
        'gap_min': float(gap.min()),
        'gap_mean_beta': float(gap_beta.mean()),
        'gap_median_beta': float(np.median(gap_beta)),
    }

    ## room selection: t, history and LML are per room, and the "actions" are the rooms
    if room_selection:
        row['pair_str'] = ' | '.join(history_str)
        for r in range(n_AFC):
            row[f't_{r}'] = t[r]
            row[f'history_str_{r}'] = history_str[r]
            row[f'history_{r}'] = canon_counts[r]
            row[f'known_{r}'] = known[r]
            row[f'LML_{r}'] = np.nan if known[r] else agent.marginal_likelihood(counts_array[r])
            row[f'emp_mean_{r}'] = float(ell_w0s @ Qs[:, r]) # prior-weighted E_ell[emp of room r]
            row[f'p_marg_{r}'] = p_marg[r]
            row[f'best_room_frac_{r}'] = frac[r]
            row[f'best_room_frac_dec_{r}'] = frac_dec[r]
        return row

    row['LML'] = agent.marginal_likelihood(counts_array)
    for a in range(n_arms):
        # row[f'p_marg_{a}'] = p_marg[a]
        row[f'best_a_frac_{a}'] = frac[a]
        row[f'best_a_frac_dec_{a}'] = frac_dec[a]
    if termination_arm:
        # row['p_marg_terminate'] = p_marg[-1]
        row['best_a_frac_terminate'] = frac[-1]
        row['best_a_frac_dec_terminate'] = frac_dec[-1]
    return row

def _diag_model_row(t, counts_array, canon_counts, history_str,
                    ell_samples, n_arms, n_outcomes, n_trials, alpha,
                    termination_arm, horizon, cost, beta_emp,
                    beta_info, p_model=None, tie_tol=None,
                    emp_agent=None, info_agent=None, ell_w0s=None):
    """Per-canonical-history MODEL diagnosticity I(A;M|h), M in {emp models..., info}.

    The counterpart to `_diag_emp_row`: where that asks how much the next action
    reveals about ell WITHIN the empowerment model, this asks how much it reveals
    about WHICH MODEL is generating the choices.

        I(A;M|h) = H(M) - sum_a p(a|h) H(M|h,a)

    EMP MODELS: `ell_w0s` sets them. An array (or None, for equal weight) is the
    single 'emp' model, M in {emp, info}. A dict {emp_type: weights}, e.g. from
    `model_ell_grid(..., emp_types=('emp_lo', 'emp_1', 'emp_hi'))`, gives one
    model per key, each a prior over the shared `ell_samples` grid (zero off its
    slice), so M in {emp_lo, emp_1, emp_hi, info}. `p_model` is the prior over
    M in that order (emp models, then info); None is uniform.

    For each emp model m, p(a|h,m) = E_{ell~m}[p(a|h,ell)] is the ell-MARGINALISED
    policy (the nuisance parameter is integrated out, not conditioned on), and
    p(a|h,info) the single info-seeking policy. Using E_ell[H(A|h,ell)] here
    instead would give I(A;M,ell|h), which double-counts the ell-diagnosticity;
    that per-model quantity is reported as `mi_{m}` (e.g. `mi_emp`, `mi_emp_lo`),
    and the joint satisfies mi_joint = mi_model + sum_m p(m) * mi_{m}.

    FAMILY SPLIT: grouping the emp models into one family F = emp vs info gives
    two further scores, each computed directly from its own definition:
    `mi_family` = I(A;F|h) -- emp (the p_model-weighted mixture of the emp
    models) vs info -- and `mi_emp_type` = I(A;M|h,F=emp) -- which emp model,
    among the emp models alone. 
    Since F is a function of M, the chain rule guarantees
        mi_model = mi_family + p(F=emp) * mi_emp_type,
    which is not used to compute them, so it doubles as a numerical check
    (asserted below). With a single emp model mi_family = mi_model and
    mi_emp_type = 0. Rank on `mi_emp_type` for histories that tell emp_lo /
    emp_1 / emp_hi apart, regardless of info.

    PRIOR vs POSTERIOR: both p(ell) and p(m) are PRIORS, not beliefs updated on h.
    This is a design-time score -- "if I showed a participant this history, how
    much would their next choice tell me?" -- not an observer's running belief.

    TIES: `mi` itself is tie-robust (with two models it is a Jensen-Shannon
    divergence between their softmax policies -- exactly JSD when p_model is
    uniform), but any argmax READING of this row is not, so the margins are
    reported on all three fronts. `tie_tol` is a log-odds threshold, default
    log(2) ~ 0.693 (winner at least 2:1 over the runner-up), and applies to each.
    `{m}` below is each emp model's name, e.g. `gap_mean_emp` or `gap_mean_emp_hi`:

      - WITHIN each emp model, across its ells: `gap_*_{m}`, `tie_frac_{m}` and
        `best_a_frac[_dec]_{m}_{a}` -- the `_diag_emp_row` diagnostics for the
        ell-split that `mi_{m}` scores. Q gaps here are scaled by `beta_emp`.
        As there, `best_a_frac_{m}_{a}` counts ells where a is AMONG the best
        (it does not sum to 1) and `_dec_` where it is uniquely best.
      - WITHIN info: `gap_info` (raw) and `gap_info_beta` = gap*`beta_info`,
        which IS the log-odds of the info agent's top two actions; `info_tie`
        flags gap_info_beta <= tie_tol, i.e. an info policy with no real
        preference.
      - BETWEEN models: `best_a_{m}` / `best_a_info` / `models_agree` (all
        models want the same action) is the hard read, and it is the one to
        distrust. An emp marginal has no single Q, so its margin is in
        probability units: `logodds_{m}_marg` = log(p_top1/p_top2), with
        `{m}_marg_tie` flagging it. `model_tie` is True when ANY model is
        indifferent, in which case `models_agree` is reading argmax noise.
        `tvd_{m}_{m'}` = 0.5*sum_a |p(a|h,m) - p(a|h,m')|, for every pair of
        models, is the scale-free 0-1 companion: how far apart two policies
        actually are.

    The Q scales of the two agents are unrelated (see TEMPERATURE), so there is
    no meaningful cross-model gap in Q units -- every between-model quantity
    here is in probability space, the only common currency.
    """

    ## determine expt type
    if np.ndim(counts_array) == 3: # a list or stack of (n_arms, n_outcomes) count matrices, one per room
        room_selection = True # choice between rooms
    else:
        room_selection = False # choice between arms

    ## init
    if room_selection:
        counts_array = np.asarray(counts_array)
    h_remaining = 1 if room_selection else int(np.min([horizon, n_trials - t]))
    n_actions = n_arms + int(termination_arm) if not room_selection else counts_array.shape[0]
    tie_tol = float(np.log(2.0)) if tie_tol is None else float(tie_tol)

    ## grid sampling of ells, and each emp model's prior weights over it
    n_ell = len(ell_samples)
    if ell_w0s is None:
        ell_w0s = np.full(n_ell, 1.0 / n_ell)
    if not isinstance(ell_w0s, dict):
        ell_w0s = {'emp': ell_w0s}
    emp_names = list(ell_w0s)
    W = np.stack([np.asarray(ell_w0s[m], dtype=float) for m in emp_names]) # (n_emp, n_ell)
    n_emp = len(emp_names)
    models = emp_names + ['info']

    ## memoised agents
    if emp_agent is None:
        emp_agent = make_agent(n_arms, n_outcomes, alpha, ell_samples, termination_arm, cost)
    if info_agent is None:
        info_agent = make_agent(n_arms, n_outcomes, alpha, None, termination_arm, cost)

    ## Q-values in sampling task
    if not room_selection:
        Qs_emp = emp_agent.Q(counts_array, h_remaining)             # (n_ell, n_actions)
        Q_info = info_agent.Q(counts_array, h_remaining)[0]         # (n_actions,)

    ## Q-values = emp of each room
    else:
        n_AFC = counts_array.shape[0]
        known = [h.startswith(KNOWN_PREFIX) for h in history_str] # known rooms: true transitions given (see `known_room_states`)
        Qs_emp = np.zeros((n_ell, n_AFC))
        for r in range(n_AFC):
            Qs_emp[:, r] = emp_agent.leaf_value(counts_array[r], known=known[r]) # (n_ell, n_AFC)
        Q_info = np.zeros(n_AFC)
        for r in range(n_AFC):
            Q_info[r] = info_agent.leaf_value(counts_array[r], known=known[r])[0] # (n_AFC,)

    ### p(a|h,m) for each model

    ## if just single action, MI is taken over single step
    if h_remaining == 1:

        ## empowerment agents: marginalise over ell
        if not room_selection:
            P_emp = np.exp(emp_agent.log_policy(counts_array, h_remaining, beta_emp))
        else:
            ## softmax over the rooms, for each ell
            P_emp = _softmax(Qs_emp * beta_emp, axis=1)
        emp_terms = [_mi_from_step(P_emp, w) for w in W] # i.e. we use the full ell grid, but each emp model has its own prior weights that appropriately 0 out the other models' ells

        ## info-seeking agent: not parameterised by ell, so a single policy
        if not room_selection:
            P_info = np.exp(info_agent.log_policy(counts_array, h_remaining, beta_info))
        else:
            P_info = _softmax(Q_info * beta_info)
            P_info = P_info[None, :] ## make it 2D for `_mi_from_step` to accept

        _, _, _, p_marg_info = _mi_from_step(P_info, None) ## don't need mi_info - trivially 0, because no ell-dependence


    ## else need to marginalise over sequences resulting from h
    else:

        ## emp terms
        log_seq_emp = _log_seq_probs(emp_agent, counts_array, t, n_trials, horizon, beta_emp)
        emp_terms = [_mi_from_log_seq(log_seq_emp, w) for w in W]

        ## info-seeker terms
        _, _, _, p_marg_info = _mi_from_sequences(info_agent, counts_array, t, n_trials, horizon, beta_info, None)

    mi_ell = [mi for (_, _, mi, _) in emp_terms]                                 # I(A;ell|h,m), per emp model
    p_marg_all = np.stack([p for (_, _, _, p) in emp_terms] + [p_marg_info], axis=0)   # p(a|h,m): (M, A) - i.e. the marginalised policy for each model, including info


    ### margins -- see TIES. tie_tol is a log-odds threshold throughout.

    ## within each emp model, across its ells: the same diagnostics `_diag_emp_row`
    ## reports -- `best_a_frac_{m}_{a}` counts ells where a is AMONG the best (so
    ## it does not sum to 1), `_dec_` where it is uniquely best.
    within_emp = {}
    for m, w in zip(emp_names, W):
        Qs_m = Qs_emp[w > 0]
        near_best = Qs_m >= Qs_m.max(axis=1, keepdims=True) - tie_tol / beta_emp
        decisive = near_best.sum(axis=1) == 1
        within_emp[m] = dict(frac=near_best.mean(axis=0),
                             frac_dec=(near_best & decisive[:, None]).mean(axis=0),
                             tie_frac=float(1.0 - decisive.mean()),
                             gap=_top2_gap(Qs_m))

    ## within info: one policy, so gap*beta_info IS its top-two log-odds
    gap_info = float(_top2_gap(Q_info)[0])
    gap_info_beta = gap_info * beta_info
    info_tie = bool(gap_info_beta <= tie_tol)

    ## between models: probability space, the only common currency
    best_a = {m: int(np.argmax(p_marg_all[k])) for k, m in enumerate(models)}
    logodds_marg = {}
    for k, m in enumerate(emp_names):
        p_sorted = np.sort(p_marg_all[k])
        logodds_marg[m] = float(np.log(p_sorted[-1] / p_sorted[-2])
                                if n_actions > 1 and p_sorted[-2] > 0 else 0.0)
    marg_tie = {m: bool(lo <= tie_tol) for m, lo in logodds_marg.items()}


    ### I(A;M|h) = H(M|h) - E_a[H(M|h,a)]

    ## p(m), over the emp models then info; H(M|h) = H(M) because the prior is independent of h
    n_models = len(models)
    if p_model is None: 
        
        ## uniform
        p_m = np.full(n_models, 1.0 / n_models) 

        ## or, if multiple emp models, half the mass on the emp models and half on info
        if n_emp > 1:
            p_m[:n_emp] = 0.5 / n_emp
            p_m[-1] = 0.5

    else:
        p_m = np.asarray(p_model, dtype=float) # None = uniform
    if p_m.shape != (n_models,):
        raise ValueError(f"p_model must give one prior per model {tuple(models)}, got {p_model!r}")
    p_m = p_m / p_m.sum()

    ## H(M) = -sum_m p(m) log p(m)
    H_M = float(_neg_p_log_p(p_m))

    ## p(m|h,a) = p(a|h,m) p(m) / p(a|h), and p(a|h) = sum_m p(m) p(a|h,m)
    p_marg_model = p_marg_all.T @ p_m # p(a|h) = sum_m p(m) p(a|h,m)
    H_marg_model = float(_neg_p_log_p(p_marg_model))
    p_m_post = np.divide(p_marg_all * p_m[:, None], p_marg_model[None, :], out=np.zeros_like(p_marg_all), where=p_marg_model > 0) # i.e. each model's posterior probability given the action
    H_M_cond = _neg_p_log_p(p_m_post.T) # transpose puts M on the last axis, so one entropy per action

    ## E_a[H(M|h,a)] = sum_a p(a|h) H(M|h,a)
    E_H_M_cond = float(p_marg_model @ H_M_cond)
    mi_model = max(H_M - E_H_M_cond, 0.0) # I(A;M|h) = H(M) - E_a[H(M|h,a)]

    ## normalise by H(M): I(A;M|h) <= min(H(A), H(M))
    mi_norm = mi_model / H_M if H_M > 0 else 0.0

    
    ### family split: I(A;M|h) = I(A;F|h) + p(F=emp) I(A;M|h,F=emp), where F = emp family vs info

    ## get marginalised policy for the emp family vs info
    p_emp_family = p_m[:n_emp].sum()
    p_m_emp = p_m[:n_emp] / p_emp_family # p(m|F=emp)
    P_family = np.stack([p_m_emp @ p_marg_all[:n_emp], p_marg_all[-1]], axis=0) # i.e. marginalised policy for the emp family vs info, where p(a|h,F=emp) = sum_{m in emp} p(m|F=emp) p(a|h,m)

    ## I(A;F|h), F = emp family vs info
    _, _, mi_family, _ = _mi_from_step(P_family, np.array([p_emp_family, p_m[-1]])) 

    ## I(A;M|h,F=emp), between the emp models
    H_emp_type, _, mi_emp_type, _ = _mi_from_step(p_marg_all[:n_emp], p_m_emp) 

    ## by the chain rule, mi_model = mi_family + p(F=emp) * mi_emp_type + p(F=info) * mi_info (since latter term is 0, it is omitted)
    assert np.isclose(mi_model, mi_family + p_emp_family * mi_emp_type), f"mi_model={mi_model}, mi_family={mi_family}, mi_emp_type={mi_emp_type}, p_emp_family={p_emp_family}"

    row = {
        'alpha': alpha,
        'horizon': horizon, 'cost': cost, 'beta_emp': beta_emp, 'beta_info': beta_info,
        **({} if room_selection else {'t': t, 'history_str': history_str, 'history': canon_counts}),
        'target': 'model',
        **{f'p_model_{m}': p_m[k] for k, m in enumerate(models)},
        'H_A_h': H_marg_model,
        'mi_model': mi_model,
        'mi_bits': mi_model / np.log(2.0),
        'mi_norm': mi_norm,
        'mi_family': mi_family,       # I(A;F|h), F = emp family vs info
        'mi_emp_type': mi_emp_type,   # I(A;M|h,F=emp), between the emp models
        'mi_emp_type_norm': mi_emp_type / H_emp_type if H_emp_type > 0 else 0.0,
        **{f'mi_{m}': mi for m, mi in zip(emp_names, mi_ell)}, # I(A;ell|h,m) -- the _diag_emp_row quantity
        'n_ell_samples': n_ell,
        'tie_tol': tie_tol,
    }

    ## tie diagnostics -- within each emp model (across its ells)
    for m, d in within_emp.items():
        row[f'tie_frac_{m}'] = d['tie_frac']
        row[f'gap_mean_{m}'] = float(d['gap'].mean())
        row[f'gap_median_{m}'] = float(np.median(d['gap']))
        row[f'gap_min_{m}'] = float(d['gap'].min())
        row[f'gap_mean_beta_{m}'] = float(d['gap'].mean() * beta_emp)
        row[f'gap_median_beta_{m}'] = float(np.median(d['gap']) * beta_emp)
    ## -- within info
    row['gap_info'] = gap_info
    row['gap_info_beta'] = gap_info_beta
    row['info_tie'] = info_tie
    ## -- between models
    for m in models:
        row[f'best_a_{m}'] = best_a[m]
    row['models_agree'] = len(set(best_a.values())) == 1
    for m in emp_names:
        row[f'logodds_{m}_marg'] = logodds_marg[m]
        row[f'{m}_marg_tie'] = marg_tie[m]
    row['model_tie'] = bool(info_tie or any(marg_tie.values()))
    for i, j in itertools.combinations(range(n_models), 2):
        row[f'tvd_{models[i]}_{models[j]}'] = float(0.5 * np.abs(p_marg_all[i] - p_marg_all[j]).sum())

    ## room selection: t, history and LML are per room, and the "actions" are the rooms
    if room_selection:
        row['pair_str'] = ' | '.join(history_str)
        for r in range(n_AFC):
            row[f't_{r}'] = t[r]
            row[f'history_str_{r}'] = history_str[r]
            row[f'history_{r}'] = canon_counts[r]
            row[f'known_{r}'] = known[r]
            row[f'LML_{r}'] = np.nan if known[r] else emp_agent.marginal_likelihood(counts_array[r]) # belief-model property, shared by both agents
            row[f'p_marg_{r}'] = p_marg_model[r]
            for k, m in enumerate(models):
                row[f'p_marg_{m}_{r}'] = p_marg_all[k, r]
            for m, d in within_emp.items():
                row[f'best_room_frac_{m}_{r}'] = d['frac'][r]
                row[f'best_room_frac_dec_{m}_{r}'] = d['frac_dec'][r]
    else:
        row['LML'] = emp_agent.marginal_likelihood(counts_array) # belief-model property, shared by both agents
        labels = [(a, a) for a in range(n_arms)] + ([(-1, 'terminate')] if termination_arm else [])
        for a, lab in labels:
            row[f'p_marg_{lab}'] = p_marg_model[a]
            for k, m in enumerate(models):
                row[f'p_marg_{m}_{lab}'] = p_marg_all[k, a]
            for m, d in within_emp.items():
                row[f'best_a_frac_{m}_{lab}'] = d['frac'][a]
                row[f'best_a_frac_dec_{m}_{lab}'] = d['frac_dec'][a]
    return row


def _diag_rows(target, states, args, ell_w0s=None, q_bounds=(None, None)):
    """Diagnosticity rows for a batch of canonical histories, sharing one set of agents.

    The task unit of `enumerate_diagnosticity`, module-level so joblib can pickle
    it. `args` are the row function's arguments after the history. The agents are
    built here and dropped on return, so their memo is shared by every history in
    the batch but never outlives it, in the parent process or in a worker.
    `q_bounds` = (emp bounds, info bounds) from `leaf_q_bounds`, or Nones.
    """
    ell_samples, n_arms, n_outcomes, _, alpha, termination_arm, _, cost = args[:8]
    emp_agent = make_agent(n_arms, n_outcomes, alpha, ell_samples, termination_arm, cost, q_bounds=q_bounds[0])
    if target == 'ell':
        return [_diag_emp_row(t, C, cc, hs, *args, agent=emp_agent, ell_w0s=ell_w0s)
                for (t, C, cc, hs, _) in states]
    info_agent = make_agent(n_arms, n_outcomes, alpha, None, termination_arm, cost, q_bounds=q_bounds[1])
    return [_diag_model_row(t, C, cc, hs, *args, emp_agent=emp_agent, info_agent=info_agent,
                            ell_w0s=ell_w0s)
            for (t, C, cc, hs, _) in states]


def enumerate_diagnosticity(n_arms=2, n_outcomes=4, n_trials=6, alphas=(0.1,),
                            termination_arm=True, beta_emp=1.0, beta_info=1.0,
                            horizons=None, costs=(0.0,),
                            n_ell_samples=200, seed=None,
                            emp_type='emp', log_ell_bounds=None, ell_prior='lognormal',
                            init_t=0, n_jobs=1,
                            target='ell', p_model=None, tie_tol=None,
                            expt='arms', n_AFC=2, n_room_samples=None, normalise_q=False,
                            known_rooms=False, max_split=None, min_split=1,
                            known_pairing='max_one'):
    """Diagnosticity of every canonical history, for one of two targets.

    Mirrors `enumerate_curves`: the same canonical-history enumeration, the same
    agent specs (one agent per value in `alphas`), and
    the same horizon / cost sweeps. Where `enumerate_curves` reports the Q/p curve
    at each ell, this reports the single scalar that summarises how much the
    action reveals about ell.

    `expt` selects WHAT the agent chooses between:
      - 'arms'  (default): the next action within one history, as above.
      - 'rooms': a room, from `n_AFC` distinct canonical histories, with
                p(r|h,ell) = softmax_r(Emp_ell(h_r) * beta_emp) -- the leaf
                empowerment of each room's belief state (see `_diag_emp_row`,
                ROOM SELECTION). One step by construction, so `horizons` is
                ignored (the `horizon` column reads 0). For target='model' the
                info agent likewise values each room by its leaf, with
                softmax_r(Info(h_r) * beta_info). `n_room_samples=None` (default) enumerates every
                unordered tuple of histories once -- quadratic in the number of
                histories for pairs, so keep n_trials small; an int instead
                draws that many tuples uniformly, with replacement across
                tuples (so one can recur), seeded by `seed`. Rows carry a
                `pair` index and per-room `t_{r}`, `history_str_{r}`,
                `orbit_size_{r}` etc; `history_str_{r}` joins against the
                'arms' output. `known_rooms=True` adds KNOWN rooms to the pool
                (true transitions given, each arm split evenly over
                `min_split`..`max_split` outcomes, min_split=0 allowing dead
                buttons; see `known_room_states`). `known_pairing` constrains
                how many known rooms a tuple may hold: 'one' (default) exactly
                one, the rest observed; 'max_one' at most one; 'any' no limit., labelled 'known:...' with
                t = NaN, LML = NaN and `known_{r}` = True.

    `target` selects WHAT the action is diagnostic OF:
      - 'ell'   (default): I(A;ell|h) -- which ell, within the empowerment model
                (`_diag_emp_row`). Takes the extra `tie_tol` (in log-odds (beta-scaled) units,
                default log(3)): how far below the top Q an action may sit and
                still count as one of the best. `best_a_frac_{a}` counts ells
                where a is among the best (ties credit every tied action, so it
                does not sum to 1); `best_a_frac_dec_{a}` counts only ells where
                a is uniquely best, with `tie_frac` taking the remainder. Select
                genuine ell-splits on the `_dec_` columns -- a plain argmax
                would score a 1e-9 Q difference as a decisive win.
      - 'model':           I(A;M|h) with M in {emp, info} -- which model, with ell
                marginalised out of the emp policy (`_diag_model_row`). Takes the
                extra `beta_info` (info agent's softmax temperature, defaults to
                `beta_emp`) and `p_model` (prior over the models; None is uniform).
                `emp_type` may here be a tuple, e.g. ('emp_lo', 'emp_1',
                'emp_hi'), splitting emp into one model per type, so M in
                {emp_lo, emp_1, emp_hi, info}; `p_model` then gives one prior per
                type, then info. `mi_emp_type` scores the split among the emp
                types alone, `mi_family` emp-vs-info (see FAMILY SPLIT). `tie_tol`
                applies here too, as a log-odds threshold on each model's own
                top-two margin: `model_tie` flags the histories where
                `models_agree` is reading argmax noise.
    Both emit `target` and `expt` columns and a comparable `mi`, so the frames concat.

    The ell prior is `ell_prior` over `emp_type`'s slice of `log_ell_bounds`
    (each type's own slice, on a shared grid, when `emp_type` is a tuple -- see
    `model_ell_grid`):
    'lognormal' is log ell ~ N(LOG_ELL_PRIOR) truncated to the slice, 'loguniform'
    uniform over it (finite bounds only), as in parameter recovery (see
    `log_ell_prior`).

    `normalise_q`: None, or a `leaf_q_bounds` mode for the emp Q-values, so
    `beta_emp` / `beta_info` share one scale. 'prior' maps emp onto a single
    range -- the prior-weighted means of the per-ell min and max leaf values, saved as
    `q_lo_emp` / `q_hi_emp` -- and info onto its own min-max leaf range, saved as
    `q_lo_info` / `q_hi_info`;
    'analytic' maps each ell onto [0, 1] with its own analytic
    min and max; 'analytic_max' divides every ell by K, the largest analytic max
    (info values are then left as they are, already normalised by the empty prior's variance).

    The ell sample is drawn ONCE and reused across every history, alpha, horizon
    and cost -- common random numbers, so the resulting mi values are directly
    comparable between histories, which is the point of the score.

    Returns a long DataFrame, one row per (alpha, horizon, cost, t,
    history_str) -- or per (alpha, cost, pair) for 'rooms'. Column names match
    `enumerate_curves` so the two merge on
    ['alpha', 'horizon', 'cost', 't', 'history_str'].

    COST: n_samples Bayes-adaptive Bellman solves per (history, alpha, horizon,
    cost) -- the same shape of cost as `enumerate_curves` with
    n_ell_samples = n_samples. `n_jobs` parallelises over interleaved batches of
    histories; each batch builds its own agents and frees them on return, so at
    most `n_jobs` memos are alive at once.
    """
    if target not in ('ell', 'model'):
        raise ValueError(f"target must be 'ell' or 'model', got {target!r}")
    if expt not in ('arms', 'rooms'):
        raise ValueError(f"expt must be 'arms' or 'rooms', got {expt!r}")

    ## shared ell sample from the prior, with its weights
    ell_samples, ell_w0s = _diag_ell_grid(target, emp_type, n_ell_samples, log_ell_bounds, ell_prior)

    ## canonical histories, optionally skipping the first init_t trials
    states = canonical_states(n_arms, n_outcomes, n_trials)
    states = [s for s in states if int(s[0]) >= init_t]

    known_states = _known_states(expt, known_rooms, n_arms, n_outcomes, max_split, min_split)
    if expt == 'rooms':
        ## rooms are valued at their leaf, so a single dummy horizon of 0
        horizons = [0]
        states = _room_tuples(states + known_states, n_AFC, n_room_samples, seed,
                              known_pairing=known_pairing if known_rooms else 'any')
    elif horizons is None:
        # horizons = [n_trials]
        horizons = [1]

    print('enumerating over ',len(states), 'trials')
    costs = [costs] if np.isscalar(costs) else list(costs)

    rows = []
    for alpha in alphas:
        for horizon in horizons:
            for cost in costs:
                desc = (f"Diagnosticity[{target}, {expt}] (alpha={alpha}, "
                        f"h={horizon}, cost={cost})")
                args = (ell_samples, n_arms, n_outcomes, n_trials, alpha,
                        termination_arm, horizon, cost, beta_emp)
                args = args + ((beta_info, p_model, tie_tol) if target == 'model'
                               else (tie_tol,))
                ## deepest leaf valued: rooms at their own state (t <= n_trials - 1); arms one pull past the last choice (t = n_trials)
                max_leaf_t = n_trials - (expt == 'rooms')
                q_bounds = (leaf_q_bounds(n_arms, n_outcomes, max_leaf_t, alpha, cost,
                                          ell_samples, ell_w0s, mode=normalise_q, known_states=known_states)
                            if normalise_q else (None, None))
                block = _run_diag_rows(target, states, args, n_jobs, desc, ell_w0s, q_bounds)
                if normalise_q == 'prior':
                    for row in block:
                        row['q_lo_emp'], row['q_hi_emp'] = q_bounds[0]
                        row['q_lo_info'], row['q_hi_info'] = q_bounds[1]

                ## rooms: index the tuples, and carry each room's orbit size
                if expt == 'rooms':
                    for p, (row, pair) in enumerate(zip(block, states)):
                        row['pair'] = p
                        for r, o in enumerate(pair[4]):
                            row[f'orbit_size_{r}'] = o
                rows.extend(block)

    df = pd.DataFrame(rows)
    df['target'] = target
    df['expt'] = expt
    df['ell_prior'] = ell_prior
    df['normalise_q'] = normalise_q
    df['known_rooms'] = bool(known_rooms)
    for k, v in _emp_type_cols(emp_type, log_ell_bounds).items():
        df[k] = v
    if ell_prior == 'lognormal':
        df['prior_loc'], df['prior_scale'] = LOG_ELL_PRIOR
    return df


def _known_states(expt, known_rooms, n_arms, n_outcomes, max_split, min_split=1):
    """The known rooms to add to the pool (`known_room_states`), or [] when `known_rooms` is off."""
    if not known_rooms:
        return []
    if expt != 'rooms':
        raise ValueError("known_rooms only applies to expt='rooms'")
    return known_room_states(n_arms, n_outcomes, max_split, min_split)


def _diag_ell_grid(target, emp_type, n_samples, log_ell_bounds, ell_prior):
    """(ell_samples, ell_w0s) for a diagnosticity run.

    target='ell' takes a single `emp_type` and gives its weight array; 'model'
    takes one or a tuple of types and gives the {emp_type: weights} dict of
    `model_ell_grid`, one emp model per type.
    """
    emp_types = (emp_type,) if isinstance(emp_type, str) else tuple(emp_type)
    if target == 'model':
        return model_ell_grid(n_samples, emp_types, log_ell_bounds, ell_prior)
    if len(emp_types) != 1:
        raise ValueError(f"target='ell' takes a single emp_type, got {emp_type!r}")
    return ell_prior_samples(n_samples, emp_type=emp_types[0],
                             log_ell_bounds=log_ell_bounds, prior=ell_prior)


def leaf_q_bounds(n_arms, n_outcomes, n_trials, alpha, cost, ells, ell_w0s, mode='prior', known_states=None):
    """Value bounds for the emp agent and the info agent (none), by `mode`.

    mode='analytic': each ell's own range of Emp = sum_o m_o^ell, m_o = max_a p(o|a),
    over all arm distributions (N arms, K outcomes, q, r = divmod(K, N)). Each
    m_o is in [0, 1] and 1 <= sum_o m_o <= min(N, K), so
      - ell < 1 (m^ell >= m, concave): min 1, all arms deterministic on one
        outcome; max (N - r) q^(1-ell) + r (q+1)^(1-ell), each arm uniform over
        its own share of the outcomes, the shares as equal as possible.
      - ell >= 1 (m^ell <= m, convex): min K^(1-ell), all arms uniform;
        max min(N, K), deterministic arms on distinct outcomes.
    Values map to (v - lo) / (hi - lo); a Dirichlet posterior never reaches the
    ends, and cost is ignored. Returns ((lo, hi) arrays over `ells`, None).

    mode='analytic_max': one range for every ell, from the smallest analytic min
    (0, as ell -> inf) to the largest analytic max (K, as ell -> 0, where the
    ell < 1 max loses its powers: (N - r) q + r (q+1) = K). Returns ((0, K), None).

    mode='prior': for each ell, the worst and best leaf values (`current_emp`) over every
    canonical history of 0..n_trials pulls. Pass the deepest leaf the task values as `n_trials`:
    the task's n_trials for arms (the one-step look-ahead from the last choice
    reaches it), n_trials - 1 for rooms (each room is valued at its own state).
    The emp range (lo, hi) is the average of these mins and maxes, weighted by
    the ell prior `ell_w0s` (an array over `ells`, or the {emp_type: weights}
    dict of `model_ell_grid`, whose types count equally). Every ell shares it,
    so hi - lo is the prior-average per-ell range. Softmax ignores the shift lo,
    so only that range sets the scale of `beta`.

    The info agent's range is its own worst and best leaf value,
    1 - Var(h) / Var(h_0), over the same histories (the worst is 0, at the empty prior).
    In the analytic modes, the info agent's leaf is left as it is, already normalised by the
    variance of the empty prior, so it gets no bounds.

    `known_states` (from `known_room_states`) adds known rooms to the histories in
    'prior' mode, so their values (info = 1, emp up to min(N, K)) fall inside the range.

    Returns ((lo, hi), (lo_info, hi_info)) in 'prior' mode, ((lo, hi), None) otherwise,
    as (emp, info) `q_bounds` for `make_agent`.
    """
    ells = np.asarray(ells, dtype=float)

    ## analytic per-ell range of sum_o (max_a p(o|a))^ell
    if mode == 'analytic':
        q, r = divmod(n_outcomes, n_arms)
        with np.errstate(divide='ignore'): # 0 ** negative in np.where's unused branch
            lo = np.where(ells < 1, 1.0, n_outcomes ** (1 - ells))
            hi = np.where(ells < 1, (n_arms - r) * float(q) ** (1 - ells) + r * float(q + 1) ** (1 - ells),
                          min(n_arms, n_outcomes))
        return (lo, hi), None

    ## one range for every ell: the analytic maxima peak at K as ell -> 0, the minima fall to 0 as ell -> inf
    if mode == 'analytic_max':
        return (0.0, float(n_outcomes)), None
    if mode != 'prior':
        raise ValueError(f"mode must be 'prior', 'analytic' or 'analytic_max', got {mode!r}")

    ## otherwise, prior-weighted average of empirical maxima

    ## each ell's best leaf value over every history of 0..n_trials pulls (canonical_states stops one short, hence +1)
    states = canonical_states(n_arms, n_outcomes, n_trials + 1)
    emp_agent = make_agent(n_arms, n_outcomes, alpha, ells, cost=cost)
    known_states = [] if known_states is None else list(known_states)
    emp_leaves = np.array([emp_agent.leaf_value(C) for (_, C, _, _, _) in states]
                          + [emp_agent.leaf_value(S, known=True) for (_, S, _, _, _) in known_states]) # (n_states, n_ells)
    lo, hi = emp_leaves.min(axis=0), emp_leaves.max(axis=0) # (n_ells,)

    ## prior-weighted average of the per-ell mins and maxes
    w = (np.mean([np.asarray(v, dtype=float) for v in ell_w0s.values()], axis=0)
         if isinstance(ell_w0s, dict) else np.asarray(ell_w0s, dtype=float))
    w = w / w.sum()
    emp_lo, emp_hi = float(w @ lo), float(w @ hi)

    ## info agent's worst and best leaf values over the same histories (no ell, so no averaging)
    info_agent = make_agent(n_arms, n_outcomes, alpha, None, cost=cost)
    info_leaves = np.array([info_agent.leaf_value(C)[0] for (_, C, _, _, _) in states]
                           + [info_agent.leaf_value(S, known=True)[0] for (_, S, _, _, _) in known_states])
    return (emp_lo, emp_hi), (float(info_leaves.min()), float(info_leaves.max()))


def _emp_type_cols(emp_type, log_ell_bounds):
    """`emp_type` and its log-ell slice as output columns; per type when there are several."""
    emp_types = (emp_type,) if isinstance(emp_type, str) else tuple(emp_type)
    if len(emp_types) == 1:
        lo, hi = emp_ell_bounds(emp_types[0], log_ell_bounds)
        return {'emp_type': emp_types[0], 'log_ell_lo': lo, 'log_ell_hi': hi}
    cols = {'emp_type': '+'.join(emp_types)}
    for m in emp_types:
        cols[f'log_ell_lo_{m}'], cols[f'log_ell_hi_{m}'] = emp_ell_bounds(m, log_ell_bounds)
    return cols


def _room_tuples(states, n_AFC, n_room_samples=None, seed=None, known_pairing='any'):
    """Tuples of `n_AFC` distinct canonical histories, packed for `_diag_rows`.

    `n_room_samples=None` gives every unordered tuple once; an int draws that many
    uniformly from the allowed tuples, with replacement across tuples.
    `known_pairing` limits the known rooms (`KNOWN_PREFIX`) per tuple: 'one' exactly
    one, the rest observed; 'max_one' at most one; 'any' no limit. Each tuple comes back in the
    per-history (t, C, canon_counts, history_str, orbit_size) layout, per room:
    ((t_0, t_1, ...), stacked C, (cc_0, ...), (hs_0, ...), (orbit_0, ...)).
    """
    n_states = len(states)
    if n_states < n_AFC:
        raise ValueError(f'only {n_states} canonical histories, cannot fill {n_AFC} distinct rooms')

    if known_pairing not in ('one', 'max_one', 'any'):
        raise ValueError(f"known_pairing must be 'one', 'max_one' or 'any', got {known_pairing!r}")
    is_known = np.array([s[3].startswith(KNOWN_PREFIX) for s in states])
    known_idx, obs_idx = np.flatnonzero(is_known).tolist(), np.flatnonzero(~is_known).tolist()
    n_known_max = {'one': 1, 'max_one': 1, 'any': n_AFC}[known_pairing]

    ## every allowed tuple, as (observed rooms..., known rooms...)
    if n_room_samples is None:
        idx = [obs + kn
               for k in range(int(known_pairing == 'one'), n_known_max + 1)
               for kn in itertools.combinations(known_idx, k)
               for obs in itertools.combinations(obs_idx, n_AFC - k)]

    ## or sample them: 'one' draws one known room and n_AFC - 1 observed ones directly;
    ## the others reject tuples with too many known rooms
    else:
        rng = np.random.default_rng(seed)
        if known_pairing == 'one' and (len(known_idx) < 1 or len(obs_idx) < n_AFC - 1):
            raise ValueError(f'known_pairing=one needs a known room and {n_AFC - 1} observed ones')
        idx = []
        while len(idx) < int(n_room_samples):
            if known_pairing == 'one':
                ii = np.append(rng.choice(obs_idx, size=n_AFC - 1, replace=False), rng.choice(known_idx))
            else:
                ii = rng.choice(n_states, size=n_AFC, replace=False)
                if is_known[ii].sum() > n_known_max:
                    continue
            idx.append(ii)
    if not idx:
        raise ValueError(f'no tuples of {n_AFC} rooms satisfy known_pairing={known_pairing!r}')
    tuples = [tuple(zip(*(states[i] for i in ii))) for ii in idx]
    return [(ts, np.stack(Cs), ccs, hss, os_) for (ts, Cs, ccs, hss, os_) in tuples]


def _run_diag_rows(target, states, args, n_jobs, desc, ell_w0s=None, q_bounds=(None, None)):
    """`_diag_rows` over `states`, serially or in `n_jobs` parallel batches, in the order of `states`."""
    if n_jobs == 1:
        return _diag_rows(target, tqdm(states, desc=desc), args, ell_w0s, q_bounds)

    ## several batches per worker, interleaved so each mixes early (deep) and late histories
    n_batches = min(len(states), 4 * effective_n_jobs(n_jobs))
    with tqdm_joblib(tqdm(total=n_batches, desc=desc)):
        batch_rows = Parallel(n_jobs=n_jobs)(
            delayed(_diag_rows)(target, states[b::n_batches], args, ell_w0s, q_bounds)
            for b in range(n_batches)
        )

    ## undo the interleaving so rows keep the order of `states`
    block = [None] * len(states)
    for b, r in enumerate(batch_rows):
        block[b::n_batches] = r
    return block


def diagnosticity_for_counts(C, n_arms=None, n_outcomes=None, n_trials=None,
                             alpha=0.1,
                             termination_arm=True, beta_emp=1.0, beta_info=1.0, horizon=None, cost=0.0,
                             n_samples=200,
                             emp_type='emp', log_ell_bounds=None, ell_prior='lognormal',
                             target='ell', p_model=None, tie_tol=None):
    """Diagnosticity for ONE arbitrary (non-canonical) count matrix.

    For scoring a real participant's history (`run_emp`) or a simulated one
    (`gen_arms`'s `counts_array`). `C` is canonicalised first: diagnosticity is
    constant on arm/outcome-relabelling orbits, so the canonical value is the
    right one, and the returned `history_str` is the canonical label that joins
    against `enumerate_diagnosticity` / `enumerate_curves` output.

    `n_trials` and `horizon` both default to "t pulls already taken, t more to
    come"; pass them explicitly to match a particular task design.

    `target` ('ell' or 'model'), `beta_info`, `p_model` and the ell prior
    (`ell_prior`, `emp_type` -- a tuple of types for 'model' -- and
    `log_ell_bounds`) behave exactly as in `enumerate_diagnosticity`.

    Returns the row dict.
    """
    if target not in ('ell', 'model'):
        raise ValueError(f"target must be 'ell' or 'model', got {target!r}")
    C = np.asarray(C, dtype=int)
    if n_arms is None or n_outcomes is None:
        n_arms, n_outcomes = C.shape
    counts_array, _ = canonical_count_matrix(C)
    canon_counts, history_str = array_to_hist(counts_array, n_arms, n_outcomes)
    t = int(counts_array.sum())
    if n_trials is None:
        n_trials = t + (t if horizon is None else horizon)
    if horizon is None:
        horizon = n_trials


    ell_samples, ell_w0s = _diag_ell_grid(target, emp_type, n_samples, log_ell_bounds, ell_prior)
    args = (ell_samples, n_arms, n_outcomes, n_trials, alpha,
            termination_arm, horizon, cost, beta_emp)
    if target == 'ell':
        row = _diag_emp_row(t, counts_array, canon_counts, history_str, *args,
                            tie_tol=tie_tol, ell_w0s=ell_w0s)
    else:
        row = _diag_model_row(t, counts_array, canon_counts, history_str, *args,
                              beta_info=beta_info, p_model=p_model,
                              tie_tol=tie_tol, ell_w0s=ell_w0s)
    row['target'] = target
    row['orbit_size'] = orbit_sequence_count(counts_array)
    row['ell_prior'] = ell_prior
    row.update(_emp_type_cols(emp_type, log_ell_bounds))
    if ell_prior == 'lognormal':
        row['prior_loc'], row['prior_scale'] = LOG_ELL_PRIOR
    return row


### Greedy sequential design: a SET of trials that is jointly diagnostic

def greedy_design(n_select, n_arms=2, n_outcomes=4, n_trials=6, alphas=(0.1,),
                  termination_arm=True, beta_emp=1.0, beta_info=1.0, costs=(0.0,),
                  n_ell_samples=200, seed=None,
                  emp_type='emp', log_ell_bounds=None, ell_prior='lognormal',
                  init_t=0, target='ell', p_model=None,
                  expt='arms', n_AFC=2, n_room_samples=None,
                  repeats='no_elements', max_branches=1024, normalise_q=False,
                  known_rooms=False, max_split=None, min_split=1,
                  known_pairing='one'):
    """Greedily choose `n_select` trials that are jointly diagnostic.

    `enumerate_diagnosticity` scores each trial under the prior alone. Here the
    set S is built one trial at a time, maximising F(S) = I(H; A_S) over a
    discrete hypothesis grid H. Each step adds the trial j with the largest gain

        Delta_j(S) = I(H; A_S, A_j) - I(H; A_S)
                   = H(A_S, A_j) - H(A_S) - H(A_j | H),

    which uses A_S _||_ A_j | H. H(A_j | H) = sum_theta w0(theta) H(A_j | theta)
    is fixed per trial; H(A_S) and H(A_S, A_j) are entropies of the marginal
    choice probabilities, so no posteriors are needed. F is monotone and
    sub-modular, so greedy is within (1 - 1/e) of the best set.

    HYPOTHESIS GRID: target='ell' uses the ell grid of `enumerate_diagnosticity`.
    target='model' uses the JOINT (model, ell) grid -- each emp ell point weighted
    p(m) w_m(ell), plus one info point -- so H pins down both the model and ell.
    (Targeting the model alone leaves ell as a nuisance shared across trials, and
    then the gain is no longer sub-modular.) What is learned about the model
    itself is reported in `H_model_*` and `H_family_*` (emp vs info).

    BRANCHES: J[b, theta] = w0(theta) prod_{i in S} p(a_i^b | h_i, theta), one row
    per sequence b of choices on the trials chosen so far, so p(a_S) = J.sum(1)
    and p(a_S, a_j) = J @ P_j. After choosing h*, each row splits into one per
    action. There are |A|^k rows after k trials; above `max_branches` they are
    resampled in proportion to p(a_S) (seeded by `seed`), and from then on the
    rows read `exact=False`.

    REPEATS: 'allow' lets any trial be chosen again. 'no_pairs' never shows the
    same tuple twice (in any order): once A vs B is chosen, B vs A is excluded but
    A vs C is not. 'no_elements' never shows the same history twice: once A vs B
    is chosen, any tuple containing A or B (e.g. A vs C) is excluded. For 'arms'
    each trial is one history, so 'no_pairs' and 'no_elements' are the same.

    Only one-step choices: 'rooms', or 'arms' with horizon 1. Candidates are the
    canonical histories (from `init_t`) or `_room_tuples` of them, plus the known
    rooms when `known_rooms`, paired by `known_pairing` (see `enumerate_diagnosticity`).

    Returns a DataFrame with one row per (alpha, cost, step): the chosen trial,
    `gain` (what it adds), `mi_cum` (the running total), `mi_single` (its score
    under the prior alone), `H_prior` and `H_post` over H (so that, while exact,
    mi_cum = H_prior - H_post), `n_branches` and `exact`.
    """
    if target not in ('ell', 'model'):
        raise ValueError(f"target must be 'ell' or 'model', got {target!r}")
    if expt not in ('arms', 'rooms'):
        raise ValueError(f"expt must be 'arms' or 'rooms', got {expt!r}")
    if repeats not in ('allow', 'no_pairs', 'no_elements'):
        raise ValueError(f"repeats must be 'allow', 'no_pairs' or 'no_elements', got {repeats!r}")
    rng = np.random.default_rng(seed)

    ### hypothesis grid: prior weights w0 and, for target='model', the model of each point

    ell_samples, ell_w0s = _diag_ell_grid(target, emp_type, n_ell_samples, log_ell_bounds, ell_prior)

    ## prior weights over ell - no model split
    if target == 'ell':
        w0 = np.asarray(ell_w0s, dtype=float)
        models, p_m = [], None

    ## prior weights over the joint (model, ell) grid
    else:
        emp_names = list(ell_w0s)

        ## stack each emp-model's ell grid
        W = np.stack([np.asarray(ell_w0s[m], dtype=float) for m in emp_names]) # (n_emp, n_ell)
        n_emp = len(emp_names)
        models = emp_names + ['info']

        ## define model prior
        if p_model is None:
            p_m = np.full(n_emp + 1, 1.0 / (n_emp + 1))
            if n_emp > 1: # half on info, half on other emp models
                p_m[:n_emp] = 0.5 / n_emp
                p_m[-1] = 0.5
        else:
            p_m = np.asarray(p_model, dtype=float)
        if p_m.shape != (n_emp + 1,):
            raise ValueError(f"p_model must give one prior per model {tuple(models)}, got {p_model!r}")
        p_m = p_m / p_m.sum()

        ## joint grid: emp ell points weighted p(m) w_m(ell), then the info point - i.e. [p_emp*w_emp_1, ..., p_emp*w_emp_G, p_info]
        w0 = np.append(p_m[:n_emp] @ W, p_m[-1])

        ## each emp ell point belongs to the one model whose block it is in (see `model_ell_grid`);
        ## one-hot maps from grid points to models, and to families (emp, info), for reporting
        model_of = np.append(np.argmax(W, axis=0), n_emp)
        to_model = np.eye(n_emp + 1)[model_of]
        to_family = np.eye(2)[(model_of == n_emp).astype(int)]

    ### candidates (i.e. histories/trials)
    states = canonical_states(n_arms, n_outcomes, n_trials)
    states = [s for s in states if int(s[0]) >= init_t]
    known_states = _known_states(expt, known_rooms, n_arms, n_outcomes, max_split, min_split)
    if expt == 'rooms':
        states = _room_tuples(states + known_states, n_AFC, n_room_samples, seed,
                              known_pairing=known_pairing if known_rooms else 'any')
    horizon = 0 if expt == 'rooms' else 1  # rooms are valued at their leaf; arms are one-step
    print('greedy design over', len(states), 'candidate trials')

    ## the histories each candidate shows: each room's, for 'rooms'
    hist = [set(s[3]) if expt == 'rooms' else {s[3]} for s in states]

    costs = [costs] if np.isscalar(costs) else list(costs)
    rows = []
    for alpha in alphas:
        for cost in costs:
            ## deepest leaf valued: rooms at their own state (t <= n_trials - 1); arms one pull past the last choice (t = n_trials)
            max_leaf_t = n_trials - (expt == 'rooms')
            q_bounds = (leaf_q_bounds(n_arms, n_outcomes, max_leaf_t, alpha, cost,
                                      ell_samples, ell_w0s, mode=normalise_q, known_states=known_states)
                        if normalise_q else (None, None))
            emp_agent = make_agent(n_arms, n_outcomes, alpha, ell_samples, termination_arm, cost, q_bounds=q_bounds[0])
            info_agent = (make_agent(n_arms, n_outcomes, alpha, None, termination_arm, cost, q_bounds=q_bounds[1])
                          if target == 'model' else None)

            ### p(a|h,theta) for every candidate. calculate once, because it does not depend on the choices

            P_all = []
            leaf = {} # rooms: (emp leaf values, info leaf value) per history, shared across tuples
            for (t, C, cc, hs, _) in tqdm(states, desc=f"Policies (alpha={alpha}, cost={cost})"):

                ## arms: the one-step policy
                if expt == 'arms':
                    P = np.exp(emp_agent.log_policy(C, horizon, beta_emp))
                    if target == 'model':
                        P = np.vstack([P, np.exp(info_agent.log_policy(C, horizon, beta_info))])

                ## rooms: softmax over each room's leaf value
                else:
                    for r, h in enumerate(hs):
                        if h not in leaf:
                            known = h.startswith(KNOWN_PREFIX) # known room: true transitions given
                            leaf[h] = (emp_agent.leaf_value(C[r], known=known),
                                       info_agent.leaf_value(C[r], known=known)[0] if target == 'model' else None)
                    Qs = np.stack([leaf[h][0] for h in hs], axis=1)      # (n_ell, n_AFC)
                    P = _softmax(Qs * beta_emp, axis=1)
                    if target == 'model':
                        Q_info = np.array([leaf[h][1] for h in hs])
                        P = np.vstack([P, _softmax(Q_info * beta_info)[None, :]])
                P_all.append(P)
            P_all = np.stack(P_all) # large matrix of choice probabilities 
            n_cand, n_hypo, n_actions = P_all.shape

            ## H(A_j | H) = sum_theta w0(theta) H(A_j | theta): 
            H_cond = _neg_p_log_p(P_all) @ w0 # This is the noise in the policy, and so is fixed for each candidate

            ### greedy loop

            ## initialise (B, n_hypo) branch matrix = w0(theta) p(a_S^b | theta) - i.e. joint probability of each sequence of choices and hypothesis starting with the prior
            J = w0[None, :].copy()
            avail = np.ones(n_cand, dtype=bool) # which candidates are still available to choose from, depending on whether repeats are allowed
            exact = True
            H_prior = float(_neg_p_log_p(w0))
            mi_cum = 0.0
            mi_single = None

            for step in range(n_select):

                pi = J.sum(axis=1)                          # p(a_S) = sum_theta w0(theta) p(a_S | theta)
                H_S = float(_neg_p_log_p(pi))               # H(A_S) = -sum_b p(a_S^b) log p(a_S^b)
                gains = np.full(n_cand, -np.inf)

                ## chunking is needed because P_all is (n_cand, n_hypo, n_actions) and J is (B, n_hypo), so matmul may be huge
                chunk = max(1, int(2e7 // (len(J) * n_actions)))
                for lo in range(0, n_cand, chunk):
                    sl = slice(lo, lo + chunk)
                    PA = np.matmul(J, P_all[sl])            # (c, B, A) = p(a_S, a_j) = sum_theta w0(theta) p(a_S | theta) p(a_j | h_j, theta)

                    ## Delta_j = H(A_S, A_j) - H(A_S) - H(A_j | H), for every candidate
                    gains[sl] = _neg_p_log_p(PA.reshape(len(PA), -1)) - H_S - H_cond[sl]
                gains[~avail] = -np.inf ## set gain to -inf for unavailable candidates
                if step == 0:
                    mi_single = gains.copy() # with one branch at the prior, the gain is the single-trial MI
                if not np.isfinite(gains).any():
                    warnings.warn(f'ran out of candidates after {step} steps')
                    break

                ## get best increment and optionally remove it from the available set
                c_best = int(np.argmax(gains))
                mi_cum += gains[c_best]
                if repeats == 'no_pairs':
                    avail &= np.array([h != hist[c_best] for h in hist])
                elif repeats == 'no_elements':
                    avail &= np.array([not (h & hist[c_best]) for h in hist])

                ## extend each branch by the chosen trial's action: J[(b,a), theta] = J[b, theta] p(a|h*, theta) - i.e. each row of J splits into one per action, weighted by the new trial's policy
                J = (J[:, :, None] * P_all[c_best][None]).transpose(0, 2, 1).reshape(-1, n_hypo)
                J = J[J.sum(axis=1) > 0]

                ## too many branches: resample them in proportion to their probability
                if len(J) > max_branches:
                    pi = J.sum(axis=1)
                    idx = rng.choice(len(J), size=max_branches, p=pi / pi.sum())
                    J = J[idx] / pi[idx, None] / max_branches
                    exact = False

                ## posteriors p(theta | a_S^b), for reporting
                pi = J.sum(axis=1)
                post = J / pi[:, None]

                ## save
                t, C, cc, hs, orbit = states[c_best]
                row = {
                    'alpha': alpha, 'horizon': horizon, 'cost': cost,
                    'beta_emp': beta_emp, 'beta_info': beta_info,
                    'step': step,
                    'gain': gains[c_best],
                    'gain_bits': gains[c_best] / np.log(2.0),
                    'mi_cum': mi_cum,
                    'mi_cum_bits': mi_cum / np.log(2.0),
                    'mi_single': mi_single[c_best],
                    'H_prior': H_prior,
                    'H_post': float(pi @ _neg_p_log_p(post)),
                    'n_branches': len(J),
                    'exact': exact,
                    'candidate': c_best,
                    **{f'p_model_{m}': p_m[k] for k, m in enumerate(models)},
                }
                if target == 'model':
                    row['H_model_prior'] = float(_neg_p_log_p(w0 @ to_model))
                    row['H_model_post'] = float(pi @ _neg_p_log_p(post @ to_model))
                    row['H_family_prior'] = float(_neg_p_log_p(w0 @ to_family))
                    row['H_family_post'] = float(pi @ _neg_p_log_p(post @ to_family))
                if expt == 'rooms':
                    row['pair_str'] = ' | '.join(hs)
                    for r in range(len(hs)):
                        row[f't_{r}'] = t[r]
                        row[f'history_str_{r}'] = hs[r]
                        row[f'history_{r}'] = cc[r]
                        row[f'known_{r}'] = hs[r].startswith(KNOWN_PREFIX)
                        row[f'orbit_size_{r}'] = orbit[r]
                else:
                    row.update({'t': t, 'history_str': hs, 'history': cc, 'orbit_size': orbit})
                rows.append(row)

    df = pd.DataFrame(rows)
    df['target'] = target
    df['expt'] = expt
    df['ell_prior'] = ell_prior
    df['normalise_q'] = normalise_q
    df['known_rooms'] = bool(known_rooms)
    for k, v in _emp_type_cols(emp_type, log_ell_bounds).items():
        df[k] = v
    if ell_prior == 'lognormal':
        df['prior_loc'], df['prior_scale'] = LOG_ELL_PRIOR
    return df


### fitting functions

## the empowerment agent, optionally split by where ell sits relative to 1
EMP_AGENT_TYPES = ('emp', 'emp_lo', 'emp_1', 'emp_hi')


def emp_ell_bounds(emp_type, log_ell_bounds, eps=1e-3):
    """Restrict `log_ell_bounds` to the slice of log ell that `emp_type` occupies.

    'emp' keeps the full range, as before. The split types carve it at log
    ell=0 (ell=1): 'emp_lo' takes the compressive region (ell<1, breadth of
    reachable outcomes), 'emp_hi' the expansive one (ell>1, control over
    individual outcomes), and 'emp_1' pins log ell=0 so only beta is free.
    `eps` keeps the two open types strictly off 0, so a fit that runs to the
    boundary stays distinguishable from 'emp_1'.

    `log_ell_bounds=None` (or a None on either side) leaves log ell unbounded
    there, so e.g. 'emp_hi' becomes (eps, inf).

    Returns (lo, hi) in log ell, with +/-inf for open sides; lo == hi for the
    pinned type.
    """
    if log_ell_bounds is None:
        log_ell_bounds = (None, None)
    lo = -np.inf if log_ell_bounds[0] is None else float(log_ell_bounds[0])
    hi = np.inf if log_ell_bounds[1] is None else float(log_ell_bounds[1])
    if emp_type == 'emp':
        return (lo, hi)
    if emp_type == 'emp_1':
        return (0.0, 0.0)
    if emp_type == 'emp_lo':
        bounds = (lo, min(hi, -eps))
    elif emp_type == 'emp_hi':
        bounds = (max(lo, eps), hi)
    else:
        raise ValueError(f"unknown empowerment agent type {emp_type!r}; "
                         f"expected one of {EMP_AGENT_TYPES}")
    if bounds[0] >= bounds[1]:
        raise ValueError(f"log_ell_bounds {tuple(log_ell_bounds)} leave no room for "
                         f"'{emp_type}'")
    return bounds


## parallelised fitting
def fit_emp(df_ppt,
            param_bounds, agent_types=['emp', 'info'],
                           horizon=None, init_t=0,
                           param_0s = None,
                           maxiter=500, tol=1e-6, n_jobs=-1,
                           ell_eps=1e-3, optimizer='grid', n_starts=25,
                           alpha_bounds=None, seed=None, verbose=True,
                           n_ell_samples=100, n_beta_samples=100, n_alpha_samples=20):
    """
    Parallelized version of fit_emp_model using joblib.

    Parameters:
    -----------
    df_ppt : pd.DataFrame
        Participant data
    param_bounds : (log_ell_bounds, beta_bounds)
        Parameter bounds, each a (lo, hi) tuple. The empowerment agent's free
        parameter is log ell, so its bounds are in log ell. `log_ell_bounds`
        may be None (or have a None side) for no bound, with
        optimizer='lbfgsb'; `beta_bounds` must be finite.
    agent_types : list of str
        Models to fit, one row per subject each. 'info' is the info-seeking
        agent (beta only); 'emp' the empowerment agent over the full log-ell range.
        Passing 'emp_lo' / 'emp_1' / 'emp_hi' instead of 'emp' splits it into
        three types by ell<1, ell=1 (a one-parameter model) and ell>1; see
        `emp_ell_bounds`.
    horizon : int or None
    k : float
    init_t : int
        Leading trials used to warm the belief without being scored. Preset
        ("horizons") rooms need init_t=0: their warm-up is the instructed
        history in `preset_history`, which is already in the belief.
    param_0s : (log_ell_0, beta_0) or None
        Optional initialisation. For 'lbfgsb' it replaces the first of the
        `n_starts` random starts (so n_starts=1 starts only from here); for
        'de' it is passed as `x0`. Either entry may be None to draw it at
        random as usual. Values are clipped into each type's bounds (e.g.
        log_ell_0 is ignored for 'info' and 'emp_1'); alpha is always drawn.
    maxiter : int
    tol : float
    n_jobs : int
        Number of parallel jobs (-1 = all cores)
    ell_eps : float
        Margin (in log ell) keeping 'emp_lo'/'emp_hi' off ell=1.
    optimizer : 'lbfgsb', 'de' or 'grid'
        'lbfgsb' (default): multi-start L-BFGS-B, which allows open bounds.
        'de': differential evolution, which needs finite bounds throughout.
        'grid': Bayesian fit by grid approximation over (log ell, beta), with
        the ell prior `log_ell_prior` and the half-normal beta prior
        `BETA_PRIOR`; see `_fit_ppt`. With `alpha_bounds`, alpha is a third
        grid axis with a uniform prior over those bounds.
    n_ell_samples, n_beta_samples, n_alpha_samples : int
        Grid sizes for optimizer='grid' (resolution only: whether alpha is
        fitted is set by `alpha_bounds`).
    n_starts : int
        Starting points for 'lbfgsb': log ell from the N(0, 2) prior over the
        type's slice, beta and alpha uniform over `beta_bounds` / `alpha_bounds`.
    alpha_bounds : (lo, hi) or None
        If given, every agent type also fits the Dirichlet concentration it
        makes posterior inferences with: within these bounds for 'lbfgsb' /
        'de' (finite, lo > 0), or under a uniform prior over them for 'grid'
        (finite, lo >= 0). None (default) fixes it to the design's `alpha`
        column, i.e. the agent knows the prior the bandits are drawn from.
    seed : int or None
        Seeds the starting points / DE population; each subject gets its own
        stream.
    verbose : bool

    Returns:
    --------
    pd.DataFrame with fitted parameters per subject
    """
    if optimizer not in ('lbfgsb', 'de', 'grid'):
        raise ValueError(f"optimizer must be 'lbfgsb', 'de' or 'grid', got {optimizer!r}")
    pids = df_ppt['id'].unique()
    seeds = np.random.SeedSequence(seed).spawn(len(agent_types) * len(pids))
    df_fits = pd.DataFrame()
    for i_type, agent_type in enumerate(agent_types):
        if agent_type == 'info':
            log_ell_bounds, beta_bounds = None, param_bounds[1]
            if param_0s is not None:
                log_ell_0, beta_0 = None, param_0s[1]
            else:
                log_ell_0, beta_0 = None, None
        else:
            log_ell_bounds = emp_ell_bounds(agent_type, param_bounds[0], eps=ell_eps)
            beta_bounds = param_bounds[1]
            if param_0s is not None:
                log_ell_0, beta_0 = param_0s[0], param_0s[1]
            else:
                log_ell_0, beta_0 = None, None

        with tqdm_joblib(tqdm(total=len(pids), desc=f"Fitting {agent_type}",
                              disable=not verbose)):
            results = Parallel(n_jobs=n_jobs)(
                delayed(_fit_ppt)(
                    pid=pid,
                    df_ppt=df_ppt.loc[df_ppt['id'] == pid],
                    log_ell_bounds=log_ell_bounds,
                    beta_bounds=beta_bounds,
                    log_ell_0=log_ell_0,
                    beta_0=beta_0,
                    horizon=horizon,
                    init_t=init_t,
                    maxiter=maxiter,
                    tol=tol,
                    verbose=False,
                    agent_type=agent_type,
                    optimizer=optimizer,
                    n_starts=n_starts,
                    alpha_bounds=alpha_bounds,
                    seed=np.random.default_rng(seeds[i_type * len(pids) + i_pid]),
                    n_ell_samples=n_ell_samples,
                    n_beta_samples=n_beta_samples,
                    n_alpha_samples=n_alpha_samples,
                )
                for i_pid, pid in enumerate(pids)
            )
        if df_fits.empty:
            df_fits = pd.DataFrame(results)
        else:
            df_fits = pd.concat([df_fits, pd.DataFrame(results)], ignore_index=True)
    return df_fits
def _fit_ppt(pid, df_ppt, log_ell_bounds, beta_bounds, horizon,
             init_t, maxiter, tol, verbose, agent_type=None,
             optimizer='grid', n_starts=10, alpha_bounds=None,
             log_ell_0=None, beta_0=None,
             popsize=15, mutation=(0.5, 1), recombination=0.7, seed=None,
             n_ell_samples=100, n_beta_samples=100, n_alpha_samples=20):
    """
    Fit model for a single subject, by multi-start L-BFGS-B ('lbfgsb'),
    differential evolution ('de'), or a Bayesian grid approximation ('grid').

    'grid': prior weights w_ij = pi(log ell_i) pi(beta_j) on an evenly spaced
    grid, NLL_ij from one broadcast pass of `_nll_from_rooms` / `_nll_from_arms`,
    then log evidence = logsumexp(log w - NLL) and log posterior = log w - NLL -
    log evidence. `log_ell` / `beta` are then posterior means (`ell` =
    exp(mean log ell)), `nll` the grid's minimum NLL (so `BIC` keeps its
    meaning), plus `log_evidence`, posterior sds, MAP cell, the posterior mass
    in the edge cells, and `_post` (grid axes and log posterior).
    With `alpha_bounds`, alpha is a third grid axis (uniform prior over
    `alpha_bounds`, `n_alpha_samples` cell midpoints), the
    weights become pi(log ell_i) pi(beta_j) pi(alpha_k), and `agent_alpha` is
    its posterior mean, with `alpha_sd` / `alpha_map` / `alpha_edge_mass`.

    The empowerment agent is optimised over log ell (bounds `log_ell_bounds`,
    +/-inf where open -- 'lbfgsb' only); the agent itself is run at
    ell = exp(log ell). `log_ell_bounds=None` marks the info-seeking agent.
    With `alpha_bounds`, alpha (the agent's Dirichlet concentration) is a
    further free parameter, last in the parameter vector; otherwise
    alpha is the design's.
    """
    
    ## hoist the data out of the DataFrame
    design = _design_from_df(df_ppt)
    if design['expt'] == 'rooms':
        rooms = _rooms_from_df(df_ppt)
    else:
        arms = _arms_from_df(df_ppt)

    ## emp vs info agent, and which parameters the optimiser actually searches
    if agent_type is None:
        agent_type = 'info' if log_ell_bounds is None else 'emp'
    fixed_log_ell = None
    if agent_type == 'info':
        bounds = [beta_bounds]
    elif log_ell_bounds[0] == log_ell_bounds[1]: ## ell pinned, e.g. 'emp_1'
        fixed_log_ell = float(log_ell_bounds[0])
        bounds = [beta_bounds]
    else:
        bounds = [log_ell_bounds, beta_bounds]
    fixed_ell = None if fixed_log_ell is None else np.exp(fixed_log_ell)
    free_ell = len(bounds) == 2
    ## alpha is fitted iff alpha_bounds is given: the search box for lbfgsb / de,
    ## the support of its uniform prior for grid. The grid only evaluates cell
    ## midpoints, so it can take lo = 0 (where the Dirichlet is improper)
    fit_alpha = alpha_bounds is not None
    if fit_alpha:
        alpha_bounds = tuple(float(b) for b in alpha_bounds)
        lo_ok = alpha_bounds[0] >= 0 if optimizer == 'grid' else alpha_bounds[0] > 0
        if not (np.all(np.isfinite(alpha_bounds)) and lo_ok and alpha_bounds[0] < alpha_bounds[1]):
            raise ValueError(f"alpha_bounds must be finite, increasing, with lo "
                             f"{'>= 0' if optimizer == 'grid' else '> 0'}; got {alpha_bounds}")
        bounds = bounds + [alpha_bounds]

    def unpack(params):
        params = list(params)
        alpha = params.pop() if fit_alpha else design['alpha']
        if free_ell: ## empowerment agent
            log_ell, beta = params
            ell = np.exp(log_ell)
        else: ## info-seeking agent, or emp with ell pinned
            ell = fixed_ell
            beta = params[0]
        return ell, beta, alpha

    def compute_nll(params):
        ell, beta, alpha = unpack(params)
        if design['expt'] == 'rooms':
            return _nll_from_rooms(rooms, design, ell, beta, alpha=alpha)
        elif design['expt'] == 'arms':
            return _nll_from_arms(arms, design, ell, beta, horizon, init_t, alpha=alpha)

    ## user-supplied starting point, in the optimiser's parameter order
    ## (log ell if free, beta, alpha if free); a None entry is drawn at random below
    x_init = ([log_ell_0] if free_ell else []) + [beta_0] + ([None] if fit_alpha else [])
    has_init = any(x is not None for x in x_init)

    rng = np.random.default_rng(seed)
    grid_out = {}
    if optimizer == 'grid':

        ## ell grid with its prior weights: none for info, the single point ell=1 for emp_1
        if agent_type == 'info':
            ells, ell_w = None, np.ones(1)
        else:
            ells, ell_w = model_ell_grid(n_ell_samples, (agent_type,), log_ell_bounds)
            ell_w = ell_w[agent_type]
        log_ells = None if ells is None else np.log(ells)

        ## beta grid, out to 4 prior sds, with its half-normal prior weights
        loc, scale = BETA_PRIOR
        betas = np.linspace(beta_bounds[0], min(beta_bounds[1], loc + 4 * scale), n_beta_samples)
        beta_w = ell_weights(betas, truncnorm(-loc / scale, np.inf, loc=loc, scale=scale))

        ## alpha grid, if fitting: uniform prior on alpha_bounds, at cell midpoints
        ## (keeps alpha=0, where the Dirichlet is improper, off the grid). Otherwise
        ## a length-1 axis at the design's alpha, so both cases share one path
        if fit_alpha:
            lo, hi = alpha_bounds
            alphas = lo + (hi - lo) * (np.arange(n_alpha_samples) + 0.5) / n_alpha_samples
            alpha_w = np.full(n_alpha_samples, 1 / n_alpha_samples)
        else:
            alphas, alpha_w = np.array([design['alpha']]), np.ones(1)

        ## NLL of every cell, (n_ell, n_beta, n_alpha): the agent's alpha is a
        ## scalar, so one broadcast (ell, beta) pass per alpha
        if design['expt'] == 'rooms':
            NLL = np.stack([_nll_from_rooms(rooms, design, ells, betas, alpha=a)
                            for a in alphas], axis=-1)
        else:
            NLL = np.stack([_nll_from_arms(arms, design, ells, betas, horizon, init_t, alpha=a)
                            for a in alphas], axis=-1)
        LL = -NLL
        log_prior = (np.log(ell_w)[:, None, None] + np.log(beta_w)[None, :, None]
                     + np.log(alpha_w)[None, None, :])
        log_joint = log_prior + LL
        log_evidence = logsumexp(log_joint) ## p(D|M) = \int p(D|theta) p(theta) dtheta
        log_post = log_joint - log_evidence  ## p(theta|D) = p(D|theta) p(theta) / \int p(D|theta) p(theta) dtheta
        post = np.exp(log_post)
        p_ell, p_beta, p_alpha = post.sum(axis=(1, 2)), post.sum(axis=(0, 2)), post.sum(axis=(0, 1))

        ## posterior summaries
        beta_hat = float(p_beta @ betas)
        i_map, j_map, k_map = np.unravel_index(np.argmax(log_post), log_post.shape)
        grid_out = {
            'log_evidence': float(log_evidence),
            'beta_sd': float(np.sqrt(p_beta @ (betas - beta_hat) ** 2)),
            'beta_map': float(betas[j_map]),
            'beta_edge_mass': float(p_beta[-1]), ## mass at the top of the beta grid
            '_post': {'log_ells': log_ells, 'betas': betas,
                      'alphas': alphas if fit_alpha else None, 'log_post': log_post},
        }
        if fit_alpha:
            alpha_hat = float(p_alpha @ alphas)
            grid_out.update({
                'alpha_sd': float(np.sqrt(p_alpha @ (alphas - alpha_hat) ** 2)),
                'alpha_map': float(alphas[k_map]),
                'alpha_edge_mass': float(p_alpha[0] + p_alpha[-1]),
            })
        else:
            alpha_hat = design['alpha']
        if log_ells is None:
            ell_hat = None
        else:
            log_ell_mean = float(p_ell @ log_ells)
            ell_hat = np.exp(log_ell_mean)
            grid_out.update({
                'log_ell_sd': float(np.sqrt(p_ell @ (log_ells - log_ell_mean) ** 2)),
                'log_ell_map': float(log_ells[i_map]),
                'log_ell_edge_mass': float(p_ell[0] + p_ell[-1]) if len(log_ells) > 1 else 0.0,
            })
        nll = float(NLL.min()) ## grid MLE
        success = True
    elif optimizer == 'de':
        x0_de = None
        if has_init:
            ## DE needs a full x0 inside the bounds: fill gaps with bound midpoints
            x0_de = [np.clip(x, *bd) if x is not None else np.mean(bd)
                     for x, bd in zip(x_init, bounds)]
        if not np.all(np.isfinite(bounds)):
            raise ValueError(f"optimizer='de' needs finite bounds, got {bounds}; "
                             f"use optimizer='lbfgsb' for open bounds")
        res = differential_evolution(
            func=compute_nll,
            bounds=bounds,
            maxiter=maxiter,
            tol=tol,
            popsize=popsize,
            mutation=mutation,
            recombination=recombination,
            seed=rng,
            x0=x0_de,
            polish=True,
            workers=1,
            updating='deferred',
            disp=False
        )
    else:
        ## starting points: log ell from its (truncated) prior, beta and alpha uniform
        starts = rng.uniform(*beta_bounds, size=(n_starts, 1))
        if free_ell:
            log_ell_starts = log_ell_prior(agent_type, bounds[0])[0].rvs(size=n_starts, random_state=rng)
            starts = np.column_stack([log_ell_starts, starts])
        if fit_alpha:
            starts = np.column_stack([starts, rng.uniform(*alpha_bounds, size=n_starts)])

        ## the first start is the user's initialisation (clipped into this type's bounds)
        if has_init:
            for j, (x, bd) in enumerate(zip(x_init, bounds)):
                if x is not None:
                    starts[0, j] = np.clip(x, *bd)

        ## L-BFGS-B from each, keeping the best; open sides go in as None
        lbfgsb_bounds = [tuple(None if np.isinf(b) else b for b in bd) for bd in bounds]
        res = None
        for x0 in starts:
            r = minimize(compute_nll, x0, method='L-BFGS-B', bounds=lbfgsb_bounds,
                         tol=tol, options={'maxiter': maxiter})
            if res is None or r.fun < res.fun:
                res = r
    if optimizer != 'grid':
        ell_hat, beta_hat, alpha_hat = unpack(res.x)
        nll = res.fun
        success = res.success
    ell_hat = None if ell_hat is None else float(ell_hat)
    log_ell_hat = None if ell_hat is None else float(np.log(ell_hat))

    ## calculate n_trials from the scored count
    if design['expt'] == 'rooms':
        n_fit_trials = len(rooms)
    else:
        n_fit_trials = len(df_ppt.loc[df_ppt['trial'] >= init_t])
    n_free_params = len(bounds) ## beta, plus ell and alpha wherever they are free
    BIC = n_free_params*np.log(n_fit_trials) + 2*nll

    return {
        'id': pid,
        'log_ell': log_ell_hat,
        'ell': ell_hat,
        'beta': beta_hat,
        'agent_alpha': float(alpha_hat),
        'fit_alpha': fit_alpha,
        'nll': nll,
        'BIC': BIC,
        'success': success,
        'n_trials': n_fit_trials,
        'agent_type': agent_type,
        **grid_out,
    }

## efficient hoisting of important info for fitting
def _design_from_df(df_ppt):

    ## get task params
    return {
        'n_arms': int(df_ppt['n_arms'].values[0]),
        'n_outcomes': int(df_ppt['n_outcomes'].values[0]),
        'n_trials': int(df_ppt['n_trials'].values[0]),
        'termination_arm': bool(df_ppt['termination_arm'].values[0]),
        'cost': float(df_ppt['cost'].values[0]),
        'alpha': float(df_ppt['alpha'].values[0]),
        'expt': str(df_ppt['expt'].values[0]) if 'expt' in df_ppt.columns else 'arms',
    }


def _counts_from_preset(history, n_arms, n_outcomes):
    """Turn a preset history -- `(((a, o), count), ...)`, or its repr as read
    back from CSV -- into the count matrix the agent starts the room with.

    Returns None for an absent/empty history, i.e. "start from a flat prior".
    This is the same encoding as the `history` column of the diagnosticity
    tables, so a preset history can be dropped straight into `gen_arms`.
    """
    if history is None or (isinstance(history, float) and np.isnan(history)):
        return None
    if isinstance(history, str):
        history = history.strip()
        if not history or history in ('()', 'nan'):
            return None
        history = ast.literal_eval(history)
    if len(history) == 0:
        return None
    counts = np.zeros((n_arms, n_outcomes), dtype=int)
    for (a_obs, o_obs), c in history:
        counts[int(a_obs), int(o_obs)] += int(c)
    return counts


def _arms_from_df(df_ppt):
    """Hoist each room's choice sequence out of the DataFrame, together with the
    belief it starts from.

    In the full task that starting belief is flat; in the preset-history
    ("horizons") task each room opens with an instructed history, carried in the
    `preset_history` column, and only the choices that follow it are scored.
    """
    cols = ['id', 'room', 'trial', 'action', 'outcome', 'terminated']
    has_history_0 = 'history_0' in df_ppt.columns
    if has_history_0:
        cols = cols + ['history_0']
        n_arms = int(df_ppt['n_arms'].values[0])
        n_outcomes = int(df_ppt['n_outcomes'].values[0])

    ## get trial info
    df = df_ppt[cols]
    df = df.sort_values(['id', 'room', 'trial'])
    rooms = []
    for _, d in df.groupby(['id', 'room'], sort=True):
        init_counts = (_counts_from_preset(d['history_0'].iloc[0], n_arms, n_outcomes)
                       if has_history_0 else None)
        rooms.append((
            d['trial'].to_numpy(dtype=int),
            d['action'].fillna(-1).to_numpy(dtype=int),
            d['outcome'].fillna(-1).to_numpy(dtype=int),
            d['terminated'].astype(bool).to_numpy(),
            init_counts,
        ))
    return rooms


def _grid_nll_result(NLL, scalar):
    """The (n_ell, n_beta) NLL accumulated by `_nll_from_arms` / `_nll_from_rooms`,
    returned as a float when both ell and beta were scalars."""
    return float(NLL[0, 0]) if scalar else NLL


# NLL of the choices under, given parameterised model
def _nll_from_arms(arms, design, ell, beta, horizon, init_t, alpha=None, trial_log_probs=None):
    """NLL of each room's choices. `ell` (scalar, 1-D grid, or None for the
    info agent) and `beta` (scalar or 1-D grid) broadcast: grids return an
    (n_ell, n_beta) array, one agent pass serving every cell since Q does not
    depend on beta. Scalars return a float.

    If `trial_log_probs` is a list, each scored trial's (log_probs, chosen)
    is appended to it: log p(a|x_t) over every action, (n_ell, n_beta, n_actions),
    and the index of the action taken."""

    n_arms = design['n_arms']
    n_outcomes = design['n_outcomes']
    n_trials = design['n_trials']
    termination_arm = design['termination_arm']
    cost = design['cost']
    if alpha is None: ## agent infers with the true prior
        alpha = design['alpha']

    ## fresh agent per evaluation: the optimiser moves ell on every call, so a shared cache would never be reused
    agent = make_agent(n_arms, n_outcomes, alpha, ell, termination_arm, cost)
    scalar = np.ndim(ell) == 0 and np.ndim(beta) == 0
    betas = np.atleast_1d(np.asarray(beta, dtype=float))

    NLL = np.zeros((agent.n_params, len(betas)))
    for trials, actions, outcomes, terminated, init_counts in arms:

        ## flat prior for the full task
        if init_counts is None:
            counts = np.zeros((n_arms, n_outcomes), dtype=int)
        
        ## or, instructed history for the horizons task
        else:
            counts = init_counts.copy()
        for i in range(len(trials)):
            t = int(trials[i])

            ## before init_t: fill the belief from the actual history - i.e. doesn't contribute to NLL
            if t < init_t:
                if terminated[i]:
                    break
                counts[actions[i], outcomes[i]] += 1
                continue

            h = (n_trials - t) if horizon is None else min(horizon, n_trials - t)
            Q = agent.Q(counts, h) ## (n_ell, n_actions)
            log_probs = log_softmax(Q[:, None, :] * betas[None, :, None], axis=-1) ## (n_ell, n_beta, n_actions)

            if trial_log_probs is not None:
                trial_log_probs.append((log_probs, n_arms if terminated[i] else int(actions[i])))

            if terminated[i]:
                NLL -= log_probs[..., n_arms]
                break

            NLL -= log_probs[..., actions[i]]
            counts[actions[i], outcomes[i]] += 1
    return _grid_nll_result(NLL, scalar)


def _rooms_from_df(df_ppt):
    """Hoist each room's choice out of the DataFrame, together with the belief
    states on offer.

    In the rooms task each room is a single choice between the `n_AFC` belief
    states in its `room_history_{k}` columns. A `room_known_{k}` column marks a
    KNOWN room, whose history is its 0/1 support matrix (see `known_room_states`);
    without that column (older data) every room is observed.

    Returns (counts_array, known, action) per choice.
    """
    n_arms = int(df_ppt['n_arms'].values[0])
    n_outcomes = int(df_ppt['n_outcomes'].values[0])
    n_AFC = int(df_ppt['n_AFC'].values[0])

    ## get choice info
    df = df_ppt.sort_values(['id', 'room'])
    rooms = []
    for _, row in df.iterrows():
        counts_array = np.zeros((n_AFC, n_arms, n_outcomes), dtype=int)
        known = np.zeros(n_AFC, dtype=bool)
        for k in range(n_AFC):
            counts = _counts_from_preset(row[f'room_history_{k}'], n_arms, n_outcomes)
            if counts is not None:
                counts_array[k] = counts
            v = row.get(f'room_known_{k}', False)
            known[k] = bool(v) if pd.notna(v) and str(v) != 'False' else False
        rooms.append((
            counts_array,
            known,
            int(row['action']),
        ))
    return rooms


# NLL of the room choices, given parameterised model
def _nll_from_rooms(rooms, design, ell, beta, alpha=None, trial_log_probs=None):
    """NLL of the room choices; `ell` and `beta` broadcast over grids, and
    `trial_log_probs` collects each choice's log probs, as in `_nll_from_arms`."""

    n_arms = design['n_arms']
    n_outcomes = design['n_outcomes']
    termination_arm = design['termination_arm']
    cost = design['cost']
    if alpha is None: ## agent infers with the true prior
        alpha = design['alpha']

    ## fresh agent per evaluation, as in _nll_from_arms
    agent = make_agent(n_arms, n_outcomes, alpha, ell, termination_arm, cost)
    scalar = np.ndim(ell) == 0 and np.ndim(beta) == 0
    betas = np.atleast_1d(np.asarray(beta, dtype=float))

    NLL = np.zeros((agent.n_params, len(betas)))
    for counts_array, known, action in rooms:

        ## Q = emp of each room's belief state (or of its true transitions, if known), (n_ell, n_AFC)
        Q = np.stack([agent.leaf_value(counts, known=kn) for counts, kn in zip(counts_array, known)], axis=-1)
        log_probs = log_softmax(Q[:, None, :] * betas[None, :, None], axis=-1) ## (n_ell, n_beta, n_AFC)
        if trial_log_probs is not None:
            trial_log_probs.append((log_probs, action))

        NLL -= log_probs[..., action]
    return _grid_nll_result(NLL, scalar)


def nll_emp(df_ppt, ell=1, horizon=None, init_t=0, beta=1, alpha=None, trial_log_probs=None):
    """NLL of the yoked choices in `df_ppt` under (ell, beta), for an agent
    inferring with concentration `alpha` (default: the design's). Returns a float.

    The scoring counterpart to `run_emp`. Extracts the sequence and the task
    constants, then scores; `_fit_ppt` skips this wrapper and reuses a single
    extraction across every evaluation of the optimiser. Rooms-task data
    (`expt == 'rooms'`) is scored with `_nll_from_rooms`. Pass a list as
    `trial_log_probs` to also collect each trial's log choice probabilities.
    """
    design = _design_from_df(df_ppt)
    if design['expt'] == 'rooms':
        return _nll_from_rooms(_rooms_from_df(df_ppt), design, ell, beta, alpha=alpha,
                               trial_log_probs=trial_log_probs)
    elif design['expt'] == 'arms':
        return _nll_from_arms(_arms_from_df(df_ppt), design,
                            ell, beta, horizon, init_t, alpha=alpha,
                            trial_log_probs=trial_log_probs)

### calculate PFs for info-seeking agent
def pareto_run(n_arms=2, n_outcomes=4, n_trials=6, alphas=(0.1,),
                        termination_arm=True, 
                        init_t=0, n_jobs=1,):

    rows = []
    for alpha in alphas:
        desc = (f"PF: alpha={alpha}")
        
        ## calculate value of root state (i.e. flat prior) with different horizons, sharing one memo
        agent = make_agent(n_arms, n_outcomes, alpha, None, termination_arm, cost=0.0)
        counts = np.zeros((n_arms, n_outcomes), dtype=int)
        for h_remaining in range(n_trials, -1, -1):
            V = agent.V(counts, h_remaining)[0]
            row = {
                'alpha': alpha,
                'V': V,
                'h_remaining': h_remaining,
            }
            rows.append(row)
    df = pd.DataFrame(rows)

    ## calculate ∆V for each horizon
    df['delta_V'] = df['V'].diff(-1)

    ## calculate c* = \frac{V(h+1) - V(h)}{(h+1)V(h+1)-hV(h)} for each horizon
    df['c_star'] = df['delta_V'] / ((df['h_remaining'] + 1) * df['V'] - df['h_remaining'] * df['V'].shift(-1))

    return df
    





