import re
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory, offset_copy
from matplotlib.ticker import LogLocator
from matplotlib.patches import Rectangle, Circle
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase
from scipy.special import softmax
from matplotlib.colors import LogNorm, same_color


def _split_counts_str(h):
    if h in ('', 'init'):
        return (h, '')
    parts = h.split('-', 1)
    return (parts[0], parts[1] if len(parts) > 1 else '')


def _add_group_brackets(ax, hs, line_offset_pts=None, label_offset_pts=None,
                        char_drop_pts=5.0, padding_pts=22):
    """Draw a labelled bracket beneath each contiguous run of histories
    sharing the same first count-pair (their "top"). Anchored at a fixed
    pixel offset below the axis rather than in axes-fraction, so the
    position is stable across rows of different heights.

    When line_offset_pts is None, each group's offset is sized to the
    longest leaf label in that group (drop = max_chars * char_drop_pts +
    padding_pts), so short-labelled groups sit close to the axis while
    long-labelled groups get pushed further down.
    """
    if not hs:
        return
    groups = []
    cur_top, _ = _split_counts_str(hs[0])
    cur_start = 0
    for i in range(1, len(hs)):
        top_i, _ = _split_counts_str(hs[i])
        if top_i != cur_top:
            groups.append((cur_top, cur_start, i - 1))
            cur_top, cur_start = top_i, i
    groups.append((cur_top, cur_start, len(hs) - 1))
    base = ax.get_xaxis_transform()
    ## ax.plot updates data limits even via a blended transform, which breaks
    ## log-scale axes when y is negative. Save/restore ylim to neutralise.
    ylim = ax.get_ylim()
    for top, s, e in groups:
        if line_offset_pts is None:
            grp_max = max(len(_split_counts_str(hs[k])[1])
                          for k in range(s, e + 1))
            drop = grp_max * char_drop_pts + padding_pts
            l_off = -drop
            lbl_off = -(drop + 3)
        else:
            l_off = line_offset_pts
            lbl_off = (label_offset_pts if label_offset_pts is not None
                       else line_offset_pts - 3)
        line_trans = offset_copy(base, fig=ax.figure, y=l_off, units='points')
        label_trans = offset_copy(base, fig=ax.figure, y=lbl_off, units='points')
        ax.plot([s - 0.35, e + 0.35], [0, 0],
                color='k', lw=1, transform=line_trans, clip_on=False)
        ax.text((s + e) / 2, 0, top + '-',
                ha='center', va='top', transform=label_trans, rotation=45,
                fontsize=9, fontweight='bold')
    ax.set_ylim(ylim)


def plot_history_panels(
    df,
    ells,
    n_arms,
    canonicalize=True,
    n_plot_trials=None,
    disagree_only=True,
    group_brackets=True,
    skip_t0=True,
    legend=False,
    ell_colors=None,
    figsize=(13, 12),
    suptitle=None,
):
    """Plot Q, P(choose arm), P(repeat or arm 0), and Δemp / P(terminate)
    panels across ells. Rows = metric, columns = history length t.

    Expects df to have been preprocessed by emp_utils.filter_histories so
    it has 'history_canon_counts_str' (if canonicalize=True) and
    'disagree' columns. Row filtering (t, disagreement) and per-panel
    layout (hist_by_t, x_local, axis sharing, brackets) all happen here;
    filter_histories itself only adds derived columns.
    """

    max_trials = int(df['t'].max()) + 1
    n_plot_trials = np.min([n_plot_trials, max_trials]) if n_plot_trials is not None else max_trials
    x_col = 'history_canon_counts_str' if canonicalize else 'history_counts_str'
    is_counts = x_col.endswith('counts_str')

    if ell_colors is None:
        default_cycle = ['tab:blue', 'tab:orange', 'tab:red',
                         'tab:green', 'tab:purple', 'tab:brown']
        ell_colors = {e: default_cycle[i % len(default_cycle)]
                      for i, e in enumerate(ells)}

    sub = df.copy()
    if n_plot_trials is not None:
        sub = sub[sub['t'] < int(n_plot_trials)]
    sub = sub[sub[x_col].astype(str) != '']
    if disagree_only:
        sub = sub[sub['disagree']]
    sub = sub.drop_duplicates(subset=['t', x_col, 'ell'])

    hist_by_t = {}
    x_local = {}
    for t in sorted(sub['t'].unique()):
        hs = (
            sub[sub['t'] == t][[x_col]]
            .drop_duplicates()
            .sort_values(x_col)[x_col]
            .tolist()
        )
        hist_by_t[t] = hs
        for i, h in enumerate(hs):
            x_local[(t, h)] = i
    sub = sub.copy()
    sub['x_local'] = sub.apply(lambda r: x_local[(r['t'], r[x_col])], axis=1)

    max_t = int(n_plot_trials) if n_plot_trials is not None else (int(sub['t'].max()) + 1)
    ts = list(range(1 if skip_t0 else 0, max_t))
    n_cols = len(ts)
    width_ratios = [max(1, len(hist_by_t.get(t, []))) for t in ts]

    n_rows = 4
    ## sharex='col' keeps the axes box and tick positions identical across
    ## rows in each column; otherwise tight_layout pads the bottom row
    ## differently for the rotated tick labels.
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=figsize,
        sharey='row',
        sharex='col',
        gridspec_kw={'width_ratios': width_ratios},
    )
    if n_cols == 1:
        axes = axes.reshape(n_rows, 1)

    styles = ['o-', 's--', 'd:']
    has_terminate = 'p_terminate' in df.columns

    for j, t in enumerate(ts):
        sub_t = sub[sub['t'] == t]
        hs = hist_by_t.get(t, [])
        xs_t = list(range(len(hs)))

        ## (1) Q-values
        ax = axes[0, j]
        for ell in ells:
            s = sub_t[sub_t['ell'] == ell].sort_values('x_local')
            c = ell_colors[ell]
            mfcs = ['white', str(c), str(c)]
            for a in range(n_arms):
                if canonicalize:
                    y_axis = f'canon_Q_{a}'
                else:
                    y_axis = f'Q_{a}'
                ax.plot(s['x_local'], s[y_axis], styles[a], color=c, alpha=0.85,
                        label=f'ell={ell}, arm {a}', markerfacecolor=mfcs[a])
            if has_terminate:
                ax.plot(s['x_local'], s['Q_terminate'], 'X-', color=c, alpha=0.85,
                        label=f'ell={ell}, terminate', markerfacecolor='none')
        ax.set_title(f't = {t}', y=1.02 + len(ells) * 0.07 + 0.02)
        if j == 0:
            ax.set_ylabel('Q')
        ax.grid(alpha=0.2)
        ax.set_xticks(xs_t)
        ax.tick_params(labelbottom=False, labelleft=True)

        best_a_col = 'canon_best_a' if canonicalize else 'best_a'
        if best_a_col in sub_t.columns:
            ## recompute disagreement scoped to the plotted ells, so that
            ## a (t, history) is only "disagree" if the ells we're actually
            ## drawing differ on best_a here. (sub_t['disagree'] reflects
            ## the full ell set in df and is trivially True everywhere when
            ## disagree_only=True pre-filtered the frame.)
            sub_t_plot = sub_t[sub_t['ell'].isin(ells)]
            disagree_per_x = sub_t_plot.groupby('x_local')[best_a_col].nunique() > 1
            trans_top = blended_transform_factory(ax.transData, ax.transAxes)
            for xi, h in zip(xs_t, hs):
                disagree = bool(disagree_per_x.get(xi, False))
                for ei, ell in enumerate(ells):
                    row = sub_t_plot[(sub_t_plot['ell'] == ell) & (sub_t_plot['x_local'] == xi)]
                    if row.empty:
                        continue
                    best_a = int(row[best_a_col].iloc[0])
                    label = 'T' if best_a == n_arms else str(best_a)
                    ax.text(xi, 1.02 + ei * 0.07, label,
                            color=ell_colors[ell], ha='center', va='bottom',
                            transform=trans_top, clip_on=False,
                            fontsize=10, fontweight='bold' if disagree else 'normal')

        if legend and j == n_cols - 1:
            ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), ncol=3)

        ## (2) Choice probabilities P(arm a)
        ax = axes[1, j]
        for ell in ells:
            s = sub_t[sub_t['ell'] == ell].sort_values('x_local')
            c = ell_colors[ell]
            mfcs = ['white', str(c), str(c)]
            for a in range(n_arms):
                if canonicalize:
                    y_axis = f'canon_p_{a}'
                else:
                    y_axis = f'p_{a}'
                ax.plot(s['x_local'], s[y_axis], styles[a], color=c, alpha=0.85,
                        label=f'ell={ell}, arm {a}', markerfacecolor=mfcs[a])
            if has_terminate:
                ax.plot(s['x_local'], s['p_terminate'], 'X-', color=c, alpha=0.85,
                        label=f'ell={ell}, terminate', markerfacecolor='none')
        chance = 1 / (n_arms + (1 if has_terminate else 0))
        ax.axhline(chance, color='k', linewidth=2, linestyle='--', alpha=0.5)
        if j == 0:
            ax.set_ylabel('P(choose arm)')
        ax.grid(alpha=0.2)
        ax.set_xticks(xs_t)
        ax.tick_params(labelbottom=False, labelleft=True)

        ## (3) P(repeat) (or P(choose arm 0) when grouped by counts)
        if is_counts:
            if canonicalize:
                y_ax = 'canon_p_0'
            else:
                y_ax = 'p_0'
            y_label = 'P(choose arm 0)'
        else:
            y_ax = 'p_repeat'
            y_label = 'P(repeat previous action)'
        ax = axes[2, j]
        if t == 0:
            ax.text(0.5, 0.5, 'no previous action',
                    ha='center', va='center', transform=ax.transAxes,
                    color='grey', fontsize=10, rotation=90)
            ax.tick_params(bottom=False, labelbottom=False)
        else:
            for ell in ells:
                s = sub_t[sub_t['ell'] == ell].sort_values('x_local')
                ax.plot(s['x_local'], s[y_ax], 'o-',
                        color=ell_colors[ell], alpha=0.85, label=f'ell={ell}')
            chance = 1 / (n_arms + (1 if has_terminate else 0))
            ax.axhline(chance, color='k', linewidth=2, linestyle='--', alpha=0.5)
            ax.set_xticks(xs_t)
            ax.tick_params(labelbottom=False)
        ax.grid(alpha=0.2)
        ax.tick_params(labelleft=True)
        if j == 0:
            ax.set_ylabel(y_label)

        ## (4) 1-step expected empowerment gain OR P(terminate)
        ax = axes[-1, j]
        if has_terminate:
            y_baseline = 1 / (n_arms + 1)
            y_label = 'P(terminate)'
        else:
            y_baseline = 0
            y_label = r'$\Delta$ Emp (one-step)'
        for ell in ells:
            s = sub_t[sub_t['ell'] == ell].sort_values('x_local')
            c = ell_colors[ell]
            if has_terminate:
                ax.plot(s['x_local'], s['p_terminate'], 'o-', color=c, alpha=0.85,
                        label=f'ell={ell}')
            else:
                if canonicalize:
                    y_axis_0 = f'canon_delta_emp_0'
                    y_axis_1 = f'canon_delta_emp_1'
                else:
                    y_axis_0 = f'delta_emp_0'
                    y_axis_1 = f'delta_emp_1'
                ax.plot(s['x_local'], s[y_axis_0], 'o-', color=c, alpha=0.85,
                        label=f'ell={ell}, arm 0')
                ax.plot(s['x_local'], s[y_axis_1], 's--', color=c, alpha=0.85,
                        label=f'ell={ell}, arm 1', markerfacecolor='none')
        ax.set_xticks(xs_t)
        if is_counts:
            leaf_labels = [_split_counts_str(h)[1] for h in hs]
            ax.set_xticklabels(leaf_labels, rotation=70, ha='right', fontsize=9)
            if group_brackets:
                _add_group_brackets(ax, hs)
        else:
            ax.set_xticklabels(hs, rotation=70, ha='right', fontsize=9)
        ax.grid(alpha=0.2)
        ax.tick_params(labelleft=True)
        ax.axhline(y_baseline, color='k', linewidth=2, linestyle='--', alpha=0.5)
        if j == 0:
            ax.set_ylabel(y_label)

    if suptitle is not None:
        fig.suptitle(suptitle, fontsize=11)
    plt.tight_layout()
    return fig, axes


def plot_tipping_points(
    tip_df,
    n_arms,
    n_plot_trials=None,
    skip_t0=True,
    group_brackets=True,
    arm_colors=None,
    log_scale=True,
    y_range=None,
    figsize=(14, 9),
    suptitle=None,
    bar_width=0.85,
    legend=True,
    last_trial_own_row=True,
):
    """Plot per-(canonical history, arm) preferred-ell intervals from
    `enumerate_tipping_intervals`. Columns are trial indices t; within each
    column the x-axis is the canonical history (lex-sorted, matching
    `plot_history_panels`), and the y-axis is ell. Each row in `tip_df` is
    drawn as a coloured vertical bar from `ell_lo` to `ell_hi`, coloured by
    `arm`. When `last_trial_own_row=True` the largest-t panel gets its own
    full-width row beneath the rest so its histories aren't squeezed.
    """

    df = tip_df.copy()
    df = df[df['history_str'].astype(str) != '']

    max_trials = int(df['t'].max()) + 1
    n_plot_trials = min(n_plot_trials, max_trials) if n_plot_trials is not None else max_trials

    ts_all = sorted(int(t) for t in df['t'].unique() if int(t) < n_plot_trials)
    if skip_t0:
        ts_all = [t for t in ts_all if t > 0]

    hist_by_t = {}
    x_local = {}
    for t in ts_all:
        hs = sorted(df[df['t'] == t]['history_str'].unique().tolist())
        hist_by_t[t] = hs
        for i, h in enumerate(hs):
            x_local[(t, h)] = i

    arms_in_df = sorted({int(a) for a in df['arm'].unique()})
    if arm_colors is None:
        default_cycle = ['tab:blue', 'tab:orange', 'tab:red',
                         'tab:green', 'tab:purple', 'tab:brown']
        arm_colors = {a: default_cycle[a % len(default_cycle)] for a in range(n_arms)}
        arm_colors[n_arms] = 'tab:grey'

    ## fixed slot layout: every history reserves one sub-column per arm that
    ## ever appears, so arm k sits at the same horizontal offset everywhere.
    n_slots = max(1, len(arms_in_df))
    slot_w = bar_width / n_slots
    arm_slot = {a: i for i, a in enumerate(arms_in_df)}

    split_rows = last_trial_own_row and len(ts_all) >= 2
    if split_rows:
        top_ts = ts_all[:-1]
        bot_t = ts_all[-1]
    else:
        top_ts = ts_all
        bot_t = None

    n_top = max(1, len(top_ts))
    top_widths = [max(1, len(hist_by_t.get(t, []))) for t in top_ts] or [1]

    fig = plt.figure(figsize=figsize)
    if split_rows:
        gs = fig.add_gridspec(
            2, n_top, width_ratios=top_widths,
            height_ratios=[1, 1.1], hspace=1.4,
        )
        ax0 = fig.add_subplot(gs[0, 0])
        axes_top = [ax0] + [fig.add_subplot(gs[0, j], sharey=ax0)
                            for j in range(1, n_top)]
        ax_bot = fig.add_subplot(gs[1, :], sharey=ax0)
        plotted = list(zip(top_ts, axes_top)) + [(bot_t, ax_bot)]
        all_axes = axes_top + [ax_bot]
    else:
        gs = fig.add_gridspec(1, n_top, width_ratios=top_widths)
        ax0 = fig.add_subplot(gs[0, 0])
        axes_top = [ax0] + [fig.add_subplot(gs[0, j], sharey=ax0)
                            for j in range(1, n_top)]
        plotted = list(zip(top_ts, axes_top))
        all_axes = axes_top

    for t, ax in plotted:
        hs = hist_by_t[t]
        sub_t = df[df['t'] == t]
        for _, row in sub_t.iterrows():
            h = row['history_str']
            if (t, h) not in x_local:
                continue
            x = x_local[(t, h)]
            arm = int(row['arm'])
            lo = float(row['ell_lo'])
            hi = float(row['ell_hi'])
            color = arm_colors.get(arm, 'tab:grey')
            slot = arm_slot.get(arm, 0)
            x_pos = x + (slot - (n_slots - 1) / 2) * slot_w
            ax.bar(
                x_pos, hi - lo, bottom=lo, width=slot_w * 0.95,
                color=color, alpha=0.9,
                edgecolor='k', linewidth=0.4,
            )

        if log_scale:
            ax.set_yscale('log')
        if y_range is not None:
            ax.set_ylim(y_range)
        ax.axhline(1.0, color='k', linewidth=1.3, alpha=0.7, zorder=1.5)

        ax.set_title(f't = {t}')
        ax.set_xticks(list(range(len(hs))))
        leaf_labels = [_split_counts_str(h)[1] for h in hs]
        ax.set_xticklabels(leaf_labels, rotation=80, ha='right', fontsize=9)
        ax.grid(alpha=0.2, which='both', axis='y')
        if group_brackets:
            _add_group_brackets(ax, hs)

    axes_top[0].set_ylabel(r'$\ell$')
    if split_rows:
        ax_bot.set_ylabel(r'$\ell$')

    if legend:
        handles, labels = [], []
        for a in arms_in_df:
            lbl = 'terminate' if a == n_arms else f'arm {a}'
            handles.append(plt.Rectangle((0, 0), 1, 1,
                                         color=arm_colors.get(a, 'tab:grey')))
            labels.append(lbl)
        fig.legend(handles, labels, loc='upper right',
                   ncol=len(labels), framealpha=0.9)

    if suptitle is not None:
        fig.suptitle(suptitle, fontsize=11, y=1.0)
    plt.tight_layout()
    return fig, all_axes


def plot_arm_curves(
    df_curves,
    n_arms,
    df_tip=None,
    termination_arm=True,
    y='p',
    arm_colors=None,
    log_x=True,
    ncols=4,
    panel_size=(3.2, 2.6),
    eps_tie=1e-8,
    suptitle=None,
    info_seeker=False,
    ML=False,
    save = True,
    show_glyph=False,
    glyph_labels=False,
    action_colors=None,
):
    """Plot Q-value (or softmax-prob) curves across ell for each (history, t)
    in `df_curves` (output of `enumerate_curves`). Returns one figure per
    trial t; each figure has a grid of panels for that trial's histories.

    `y='Q'` plots Q_a vs ell; `y='p'` plots softmax choice probabilities.
    For all histories on a single axis (including empowerment), see
    `plot_emp_curves`.

    Each panel gets a short strip beneath the curve plot showing which
    action(s) is the argmax across ell. When `df_tip` is provided, the strip
    is built from `df_tip`'s per-arm preferred intervals — horizontal bars
    coloured by arm and stacked by arm slot. When `df_tip` is not provided,
    the strip is derived directly from the curves in `df_curves`: at each
    sampled ell, plot a `|` marker at the arm slot of every action whose Q
    is within `eps_tie` of the max for that ell. Match `eps_tie` to the
    value used when building `df_tip` to make the two strips agree.

    With `show_glyph`, each panel has its history drawn as a glyph above it
    (see `history_glyph_artists`) in place of the history-string title;
    `glyph_labels` keeps the string as well. Glyph tokens are coloured by
    `action_colors`, defaulting to `arm_colors`.

    Returns a dict mapping t -> (fig, main_axes) where main_axes is a 2D
    numpy array of main axes for that trial's grid.
    """
    if 'history_str' not in df_curves.columns or len(df_curves) == 0:
        raise ValueError("df_curves is empty or missing 'history_str'")
    if y not in ('Q', 'p'):
        raise ValueError(f"y must be 'Q' or 'p', got {y!r}")

    panels_by_t = {}
    for t, history_str in (df_curves[['t', 'history_str']]
                           .drop_duplicates()
                           .sort_values(['t', 'history_str'])
                           .itertuples(index=False, name=None)):
        panels_by_t.setdefault(int(t), []).append(history_str)

    ts = sorted(panels_by_t.keys())

    if arm_colors is None:
        default_cycle = [
            'tab:blue', 'tab:red', 'tab:green',
            # 'tab:blue', 'tab:orange', 'tab:red',
            #              'tab:green', 'tab:purple', 'tab:brown',
                         ]
        arm_colors = {a: default_cycle[a % len(default_cycle)] for a in range(n_arms)}
        if termination_arm:
            arm_colors[n_arms] = 'tab:grey'
    if action_colors is None:
        action_colors = arm_colors

    ell_lo = df_curves['ell'].min()
    ell_hi = df_curves['ell'].max()

    ## glyph row height, in the same units as the (4, 1.2) curve / strip rows
    glyph_h = 2.2 if show_glyph else 0.
    panel_h = panel_size[1] * (1.25 + glyph_h / 4)
    figs_by_t = {}

    for t in ts:
        histories = panels_by_t[t]
        n_p = len(histories)
        nr = (n_p + ncols - 1) // ncols
        figsize = (panel_size[0] * ncols, nr * panel_h + 0.6)

        fig = plt.figure(figsize=figsize, constrained_layout=False)
        outer = fig.add_gridspec(nr, ncols, hspace=0.55, wspace=0.3)
        main_axes = np.empty((nr, ncols), dtype=object)
        strip_axes = np.empty((nr, ncols), dtype=object)
        glyph_axes = np.empty((nr, ncols), dtype=object)
        for i in range(nr):
            for j in range(ncols):
                if show_glyph:
                    inner = outer[i, j].subgridspec(
                        3, 1, height_ratios=[glyph_h, 4, 1.2], hspace=0.08)
                    glyph_axes[i, j] = fig.add_subplot(inner[0])
                    main_spec, strip_spec = inner[1], inner[2]
                else:
                    inner = outer[i, j].subgridspec(
                        2, 1, height_ratios=[4, 1.2], hspace=0.08)
                    main_spec, strip_spec = inner[0], inner[1]
                ax_main = fig.add_subplot(main_spec)
                ax_strip = fig.add_subplot(strip_spec, sharex=ax_main)
                main_axes[i, j] = ax_main
                strip_axes[i, j] = ax_strip

        ax_flat = main_axes.flat
        strip_flat = strip_axes.flat
        glyph_flat = glyph_axes.flat

        for i, history_str in enumerate(histories):
            ax = ax_flat[i]
            sub = (df_curves[(df_curves['history_str'] == history_str)
                           & (df_curves['t'] == t)]
                   .sort_values('ell'))
            for a in range(n_arms):
                ax.plot(sub['ell'], sub[f'{y}_{a}'], '-',
                        color=arm_colors[a], label=f'arm {a}', alpha=0.9)
            if termination_arm and f'{y}_terminate' in sub.columns:
                ax.plot(sub['ell'], sub[f'{y}_terminate'], '-',
                        color=arm_colors[n_arms], label='terminate', alpha=0.9)
            if log_x:
                ax.set_xscale('log')
                decades = np.log10(ell_hi) - np.log10(ell_lo)
                log_ticks = np.logspace(np.ceil(np.log10(ell_lo)), np.floor(np.log10(ell_hi)), num=int(decades) + 1)
                ax.set_xticks(log_ticks)
            if show_glyph:
                plot_history_glyph(history_str, ax=glyph_flat[i],
                                   action_colors=action_colors,
                                   title=history_str if glyph_labels else None)
                if ML:
                    ax.set_title(f'ML = {sub["ML"].iloc[0]:.3f}', fontsize=9)
            elif ML:
                ax.set_title(f'{history_str}\nML = {sub["ML"].iloc[0]:.3f}', fontsize=9)
            else:
                ax.set_title(history_str, fontsize=9)
            ax.grid(alpha=0.25, which='both')
            if i % ncols == 0:
                ax.set_ylabel(y)

            chance = 1 / (n_arms + (1 if termination_arm else 0))
            if y == 'p':
                ax.axhline(chance, color='k', 
                           linestyle='--', 
                           linewidth=1, 
                        #    alpha=0.7,
                        zorder=1.5)
            
            ## let's also plot info_p_a and info_p_terminate as coloured dotted lines
            if info_seeker:
                for a in range(n_arms):
                    ax.plot(sub['ell'], sub[f'info_p_{a}'], ':',
                            color=arm_colors[a], label=f'Info-seeker: arm {a}', 
                            linewidth=2,
                            # alpha=0.7
                            )
                if termination_arm and 'info_p_terminate' in sub.columns:
                    ax.plot(sub['ell'], sub['info_p_terminate'], ':',
                            color=arm_colors[n_arms], label='Info-seeker: terminate', 
                            linewidth=2,
                            # alpha=0.7
                            )

            strip_ax = strip_flat[i]
            arms_present = []
            if df_tip is not None:
                sub_tip = df_tip[(df_tip['history_str'] == history_str)
                                 & (df_tip['t'] == t)]
                arms_present = sorted({int(a) for a in sub_tip['arm'].unique()})
                for slot, arm in enumerate(arms_present):
                    arm_rows = sub_tip[sub_tip['arm'] == arm]
                    for _, r in arm_rows.iterrows():
                        strip_ax.barh(
                            slot, r['ell_hi'] - r['ell_lo'], left=r['ell_lo'],
                            height=0.8, color=arm_colors.get(arm, 'tab:grey'),
                            alpha=0.9, edgecolor='k', linewidth=0.4,
                        )
            else:
                arm_labels = list(range(n_arms))
                Q_cols = [f'Q_{a}' for a in range(n_arms)]
                p_cols = [f'p_{a}' for a in range(n_arms)]
                if termination_arm and 'Q_terminate' in sub.columns:
                    Q_cols.append('Q_terminate')
                    p_cols.append('p_terminate')
                    arm_labels.append(n_arms)
                Q_matrix = sub[Q_cols].values
                p_matrix = sub[p_cols].values
                ells_arr = sub['ell'].values
                # max_per_row = Q_matrix.max(axis=1, keepdims=True)
                max_per_row = p_matrix.max(axis=1, keepdims=True)
                # co_argmax = np.abs(Q_matrix - max_per_row) < eps_tie
                co_argmax = np.abs(p_matrix - max_per_row) < eps_tie
                arms_present = [arm_labels[k] for k in range(len(arm_labels))
                                if co_argmax[:, k].any()]
                for slot, arm in enumerate(arms_present):
                    k = arm_labels.index(arm)
                    ells_for_arm = ells_arr[co_argmax[:, k]]
                    strip_ax.scatter(
                        ells_for_arm, np.full(len(ells_for_arm), slot),
                        color=arm_colors.get(arm, 'tab:grey'),
                        marker='|', s=80, linewidths=1.2,
                    )

            if arms_present:
                strip_ax.set_yticks(range(len(arms_present)))
                strip_ax.set_yticklabels(
                    ['T' if a == n_arms else str(a) for a in arms_present],
                    fontsize=7)
                strip_ax.set_ylim(-0.5, len(arms_present) - 0.5)
            strip_ax.grid(alpha=0.2, axis='x', which='both')
            ax.tick_params(labelbottom=False)
            if i // ncols == nr - 1:
                strip_ax.set_xlabel(r'$\ell$')

        for j in range(n_p, nr * ncols):
            ax_flat[j].set_visible(False)
            strip_flat[j].set_visible(False)
            if show_glyph:
                glyph_flat[j].set_visible(False)

        handles, labels = main_axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right',
                   ncol=len(labels), framealpha=0.9)
        title = f't = {t}' if suptitle is None else f'{suptitle}  |  t = {t}'
        fig.suptitle(title, fontsize=12, fontweight='bold')
        figs_by_t[t] = (fig, main_axes)
    

    return figs_by_t


## ---------------------------------------------------------------------------
## history glyphs: a visual stand-in for history strings like 'a0o0:2-a1o1:1'.
## A plus-shaped grid of 5 cells; outcome o gets the cell in direction
## HISTORY_OUTCOME_DIRS[o] from the (empty) centre, and each (a, o) observation
## is a token in that cell, coloured by action.
## ---------------------------------------------------------------------------

HISTORY_OUTCOME_DIRS = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0), # up, right, down, left
                        # 4: (-1, 1) # , upper left??
                        }  
HISTORY_ACTION_COLORS = ['tab:blue', 'tab:red', 'tab:green', 'tab:orange',
                         'tab:purple', 'tab:brown']


def parse_history_str(history):
    """'a0o0:2-a1o1:1' -> {(0, 0): 2, (1, 1): 1}; '' / 'init' -> {}."""
    counts = {}
    if history in ('', 'init', None):
        return counts
    for tok in str(history).split('-'):
        m = re.fullmatch(r'a(\d+)o(\d+):(\d+)', tok.strip())
        if m is None:
            raise ValueError(f'cannot parse history token {tok!r} in {history!r}')
        a, o, c = map(int, m.groups())
        counts[(a, o)] = counts.get((a, o), 0) + c
    return counts


def _token_offsets(n, min_grid=2):
    """Centres (in units of cell size, relative to cell centre) and radius
    for n tokens packed on a near-square grid inside one cell. The grid is
    at least `min_grid` wide so token size only shrinks once a cell gets
    crowded, rather than a lone token filling its cell."""
    if n == 0:
        return [], 0.
    ncol = int(np.ceil(np.sqrt(n)))
    nrow = int(np.ceil(n / ncol))
    pitch = 0.84 / max(ncol, nrow, min_grid)
    offsets = []
    for i in range(n):
        r, c = divmod(i, ncol)
        n_in_row = min(ncol, n - r * ncol)  # centre a partial last row
        x = (c - (n_in_row - 1) / 2) * pitch
        y = ((nrow - 1) / 2 - r) * pitch
        offsets.append((x, y))
    return offsets, 0.42 * pitch


def history_glyph_artists(history, center=(0., 0.), size=1., action_colors=None,
                          outcome_dirs=None, transform=None,
                          cell_kw=None, token_kw=None):
    """Build (but don't add) the patches for one history glyph.

    `history` is a history string or a {(a, o): count} dict. `size` is the
    side of one cell, so the glyph spans 3*size. `transform` is applied to
    every patch (e.g. a legend handlebox transform); None leaves them in
    the data coords of whatever axes they get added to.
    """
    counts = parse_history_str(history) if not isinstance(history, dict) else history
    action_colors = HISTORY_ACTION_COLORS if action_colors is None else action_colors
    outcome_dirs = HISTORY_OUTCOME_DIRS if outcome_dirs is None else outcome_dirs
    cell_kw = {'facecolor': '0.96', 'edgecolor': '0.55', 'linewidth': 0.6, **(cell_kw or {})}
    token_kw = {'edgecolor': 'white', 'linewidth': 0.3, **(token_kw or {})}
    cx, cy = center

    by_outcome = {}
    for (a, o), c in sorted(counts.items()):
        if o not in outcome_dirs:
            raise ValueError(f'outcome {o} has no glyph position (outcome_dirs has '
                             f'{sorted(outcome_dirs)})')
        by_outcome.setdefault(o, []).extend([a] * c)

    artists = []
    for dx, dy in [(0, 0)] + [outcome_dirs[o] for o in sorted(outcome_dirs)]:
        artists.append(Rectangle((cx + (dx - 0.5) * size, cy + (dy - 0.5) * size),
                                 size, size, **cell_kw))
    for o, actions in by_outcome.items():
        dx, dy = outcome_dirs[o]
        offsets, r = _token_offsets(len(actions))
        for a, (ox, oy) in zip(actions, offsets):
            color = (action_colors[a] if isinstance(action_colors, dict)
                     else action_colors[a % len(action_colors)])
            artists.append(Circle((cx + (dx + ox) * size, cy + (dy + oy) * size),
                                  r * size, facecolor=color, **token_kw))
    if transform is not None:
        for art in artists:
            art.set_transform(transform)
    return artists


AGENT_IMG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              'expt', 'Experiment6 - rooms', 'img', 'Agent.png')
_agent_img = None


def draw_history_glyph(ax, history, center=(0., 0.), size=1., show_agent=True, **kwargs):
    """Add a history glyph to `ax` in data coords (see history_glyph_artists).
    Tokens are circles, so use an equal-aspect axis to keep them round.
    With `show_agent`, the agent image is drawn in the centre cell."""
    global _agent_img
    artists = history_glyph_artists(history, center=center, size=size, **kwargs)
    for art in artists:
        ax.add_patch(art)
    if show_agent:
        if _agent_img is None:
            _agent_img = plt.imread(AGENT_IMG_PATH)
        cx, cy, h = center[0], center[1], 0.4 * size
        ax.imshow(_agent_img, extent=(cx - h, cx + h, cy - h, cy + h), zorder=3)
    return artists


def plot_history_glyph(history, ax=None, size=1., title=None, **kwargs):
    """Standalone glyph on its own (possibly new) axis. Returns ax."""
    if ax is None:
        _, ax = plt.subplots(figsize=(1.2, 1.2))
    draw_history_glyph(ax, history, size=size, **kwargs)
    lim = 1.55 * size
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.axis('off')
    if title is not None:
        ax.set_title(title, fontsize=6)
    return ax


class _HistoryHandle:
    """Legend proxy: a line colour plus a history to draw as a glyph."""
    def __init__(self, history, color, lw=2.0):
        self.history, self.color, self.lw = history, color, lw


class _HistoryGlyphHandler(HandlerBase):
    """Legend handler drawing a short line sample followed by the glyph."""
    def __init__(self, action_colors=None, outcome_dirs=None, **kw):
        super().__init__(**kw)
        self.action_colors, self.outcome_dirs = action_colors, outcome_dirs

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width,
                       height, fontsize, trans):
        x0, y0 = -xdescent, -ydescent
        size = height / 3
        glyph_w = 3 * size
        line_end = x0 + max(width - glyph_w - 0.3 * fontsize, 0.3 * width)
        line = Line2D([x0, line_end], [y0 + height / 2] * 2,
                      color=orig_handle.color, lw=orig_handle.lw,
                      solid_capstyle='butt', transform=trans)
        glyph = history_glyph_artists(
            orig_handle.history,
            center=(x0 + width - glyph_w / 2, y0 + height / 2), size=size,
            action_colors=self.action_colors, outcome_dirs=self.outcome_dirs,
            transform=trans, cell_kw={'linewidth': 0.4})
        return [line] + glyph


def history_glyph_legend(ax, histories, colors, action_colors=None,
                         outcome_dirs=None, show_text=False, glyph_height=5,
                         fontsize=7, **legend_kw):
    """Legend on `ax` with one (line colour, glyph) entry per history.
    `glyph_height` is the glyph height in units of `fontsize`. With
    `show_text` the history string is kept as the entry's label."""
    handles = [_HistoryHandle(h, c) for h, c in zip(histories, colors)]
    labels = [h if show_text else '' for h in histories]
    legend_kw = {'handleheight': glyph_height, 'handlelength': glyph_height + 1.5,
                 'handletextpad': 0.4 if show_text else 0., 'labelspacing': 0.3,
                 'columnspacing': 1.0, 'framealpha': 0.9, **legend_kw}
    handler = _HistoryGlyphHandler(action_colors=action_colors, outcome_dirs=outcome_dirs)
    return ax.legend(handles, labels, fontsize=fontsize,
                     handler_map={_HistoryHandle: handler}, **legend_kw)


def plot_emp_curves(df_curves, y='emp', beta=1.0, log_x=True, figsize=(7, 4.5),
                    cmap='viridis', suptitle=None, history_repr='text',
                    action_colors=None, glyph_labels=False, show_info=True,
                    ax=None):
    """Plot a per-history quantity vs ell for every history in `df_curves`
    on one axis, one line per history, coloured by history (ordered by t,
    then history_str, along `cmap`). Returns (fig, ax).

    `y='emp'` plots the empowerment of the current belief state
    (`current_emp`); `y='p'` plots, at each ell, the softmax of `current_emp`
    across the plotted histories, softmax(emp / temp) -- i.e. the probability
    of choosing each history if its empowerment were its value. The softmax
    runs over exactly the histories in `df_curves`, so filter it to the set
    being compared (and to a single alpha / horizon / cost) first.

    With `show_info` (and a `current_info` column), each history's
    ell-independent info value is drawn as a dashed horizontal line in its
    curve colour -- raw for `y='emp'`, and softmax(info / temp) across the
    same histories for `y='p'`.

    `history_repr` sets how histories are identified: 'text' (history strings
    in the legend), 'glyph' (legend of line sample + history glyph) or 'inset'
    (a side panel with one glyph per history, underlined in its curve colour).
    `action_colors` colours glyph tokens by action; `glyph_labels` also
    prints the history strings next to the glyphs; 'none' draws no history
    key at all.

    With `ax`, the curves are drawn into that existing axis (no new figure,
    no tight_layout), e.g. as one panel of a bigger figure; `history_repr`
    must then not be 'inset'.
    """
    if y not in ('emp', 'p'):
        raise ValueError(f"y must be 'emp' or 'p', got {y!r}")
    if history_repr not in ('text', 'glyph', 'inset', 'none'):
        raise ValueError(f"history_repr must be 'text', 'glyph', 'inset' or 'none', got {history_repr!r}")
    if ax is not None and history_repr == 'inset':
        raise ValueError("history_repr='inset' needs its own figure; pass ax=None")
    ax_given = ax is not None
    histories = (df_curves[['t', 'history_str']]
                 .drop_duplicates()
                 .sort_values(['t', 'history_str'])['history_str']
                 .tolist())
    colors = plt.get_cmap(cmap)(np.linspace(0, 1, max(len(histories), 2)))

    ## (ell x history) grid of empowerments
    if df_curves.duplicated(['ell', 'history_str']).any():
        raise ValueError('df_curves has several rows per (ell, history_str); '
                         'filter it to a single alpha / horizon / cost first')
    emp =(df_curves.pivot(index='ell', columns='history_str', values='current_emp')
           .sort_index()[histories])
    if y == 'p':
        vals = pd.DataFrame(softmax(emp.values * beta, axis=1),
                            index=emp.index, columns=emp.columns)
        y_label = 'p'
    else:
        vals, y_label = emp, 'emp'

    info = None
    if show_info and 'current_info' in df_curves.columns:
        info = df_curves.groupby('history_str')['current_info'].first()[histories]
        if y == 'p':
            info = pd.Series(softmax(info.values * beta), index=info.index)

    if history_repr == 'inset':
        ## side panel of glyphs, roughly as tall as the main axis
        n = len(histories)
        g_nrows = max(1, min(n, int(np.ceil(np.sqrt(2 * n)))))
        g_ncols = int(np.ceil(n / g_nrows))
        cell_in = figsize[1] / g_nrows
        fig = plt.figure(figsize=(figsize[0] + g_ncols * cell_in, figsize[1]))
        gs = fig.add_gridspec(1, 2, width_ratios=[figsize[0], g_ncols * cell_in], wspace=0.05)
        ax = fig.add_subplot(gs[0])
        ggs = gs[1].subgridspec(g_nrows, g_ncols, wspace=0.05, hspace=0.25 if glyph_labels else 0.05)
        for i, (color, h) in enumerate(zip(colors, histories)):
            r, c = i % g_nrows, i // g_nrows  # fill column-major, like a legend
            gax = fig.add_subplot(ggs[r, c])
            plot_history_glyph(h, ax=gax, action_colors=action_colors,
                               title=h if glyph_labels else None)
            gax.set_ylim(-1.9, 1.55)
            gax.plot([-1.2, 1.2], [-1.75, -1.75], color=color, lw=2.5,
                     solid_capstyle='butt')
    elif ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    for color, history_str in zip(colors, histories):
        ax.plot(vals.index, vals[history_str], '-', color=color,
                label=history_str, alpha=0.9)
        if info is not None:
            ax.axhline(info[history_str], color=color, linestyle='--',
                       linewidth=1.2, alpha=0.9)
    if y == 'p':
        ax.axhline(1 / len(histories), color='0.4', linestyle=':',
                   linewidth=1, zorder=1.5)
    if log_x:
        ax.set_xscale('log')
    ax.set_xlabel(r'$\ell$')
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.25, which='both')
    if history_repr == 'text':
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7,
                  ncol=max(1, len(histories) // 25), framealpha=0.9)
    elif history_repr == 'glyph':
        glyph_height, spacing, fontsize = 5, 0.3, 7
        rows_fit = max(1, int(figsize[1] * 72 / ((glyph_height + spacing) * fontsize)))
        history_glyph_legend(ax, histories, colors, action_colors=action_colors,
                             show_text=glyph_labels, glyph_height=glyph_height,
                             fontsize=fontsize, labelspacing=spacing,
                             loc='center left', bbox_to_anchor=(1.02, 0.5),
                             ncol=int(np.ceil(len(histories) / rows_fit)))
    if suptitle is not None:
        ax.set_title(suptitle, fontsize=12, fontweight='bold')
    ## tight_layout fights the glyph subgridspec, and a caller-owned figure
    ## does its own layout
    if history_repr != 'inset' and not ax_given:
        fig.tight_layout()
    return fig, ax


def _heatmap_metric_spec(metric, cmap):
    """Resolve a heat `metric` into the data columns to pivot, the columns
    used to build the heat value, the info-seeker columns, a colorbar label,
    whether the scale is symmetric about zero, and a default cmap.

    Returns (value_cols, info_cols, build_heat, cbar_label, symmetric, cmap).
    `build_heat(pivot, cols)` turns a pivot (with a column level matching
    `cols`) into the 2D heat array.
    """
    if metric in ('arms', 'p_diff'):
        value_cols = ['p_0', 'p_1']
        info_cols = ['info_p_0', 'info_p_1']
        cbar_label = 'p₀ − p₁'
        symmetric = True
        cmap = 'RdBu' if cmap is None else cmap

        def build_heat(pivot, cols):
            return (pivot[cols[0]] - pivot[cols[1]]).values
    elif metric == 'p_terminate':
        value_cols = ['p_terminate']
        info_cols = ['info_p_terminate']
        cbar_label = 'P(terminate)'
        symmetric = False
        cmap = 'viridis' if cmap is None else cmap

        def build_heat(pivot, cols):
            return pivot[cols[0]].values
    elif metric == 'rooms':
        ## columns added by _add_room_softmax
        value_cols = ['p_room']
        info_cols = ['info_p_room']
        cbar_label = 'p(room)'
        symmetric = False
        cmap = 'viridis' if cmap is None else cmap

        def build_heat(pivot, cols):
            return pivot[cols[0]].values
    else:
        raise ValueError(f"unknown metric {metric!r}; expected 'arms' (or 'p_diff'), "
                         "'p_terminate' or 'rooms'")
    return value_cols, info_cols, build_heat, cbar_label, symmetric, cmap


def _add_room_softmax(df_curves, y_axis, temp):
    """Add `p_room` = softmax(current_emp / temp) across all histories
    ("rooms") sharing a (y_axis, ell) cell, and `info_p_room` = the same
    softmax of current_info (ell-independent) when that column exists."""
    if df_curves.duplicated([y_axis, 'ell', 'history_str']).any():
        raise ValueError(f'df_curves has several rows per ({y_axis}, ell, history_str); '
                         'filter it to a single horizon / cost first')
    df_curves = df_curves.copy()
    sm = lambda v: softmax(v.values / temp)
    df_curves['p_room'] = (df_curves.groupby([y_axis, 'ell'])['current_emp']
                           .transform(sm))
    if 'current_info' in df_curves.columns:
        df_curves['info_p_room'] = (df_curves.groupby([y_axis, 'ell'])['current_info']
                                    .transform(sm))
    return df_curves


def _heatmap_limits(heat, symmetric, center=0.):
    """Per-array (vmin, vmax) for a heat panel. Symmetric metrics centre on
    `center` with a small floor so a near-flat panel doesn't blow up the scale;
    asymmetric metrics use the data range (with a small floor)."""
    if symmetric:
        vmax_abs = max(abs(np.nanmin(heat) - center), abs(np.nanmax(heat) - center))
        if vmax_abs < 1e-3:
            vmax_abs = 1e-3
        return center - vmax_abs, center + vmax_abs
    vmin = float(np.nanmin(heat))
    vmax = float(np.nanmax(heat))
    if vmax - vmin < 1e-3:
        vmax = vmin + 1e-3
    return vmin, vmax


def _draw_room_pair_glyphs(ax, rooms, cmap, action_colors=None, labels=False):
    """Both rooms' glyphs side by side on `ax` ('left' = rooms[0], whose
    probability is plotted), each underlined in the colour of its end of
    `cmap` (high p(left) -> top of cmap)."""
    cm = plt.get_cmap(cmap)
    for room, x, c in [(rooms[0], -2.1, cm(1.0)), (rooms[1], 2.1, cm(0.0))]:
        draw_history_glyph(ax, room, center=(x, 0.), action_colors=action_colors)
        ax.plot([x - 1.2, x + 1.2], [-1.75, -1.75], color=c, lw=2.5,
                solid_capstyle='butt')
        if labels:
            ax.text(x, 1.7, room, ha='center', va='bottom', fontsize=6)
    ax.text(0., 0., 'vs', ha='center', va='center', fontsize=8)
    ax.set_xlim(-3.7, 3.7)
    ax.set_ylim(-1.9, 2.1 if labels else 1.55)
    ax.set_aspect('equal')
    ax.axis('off')


def plot_heatmap(
    df_curves,
    y_axis='alpha',
    metric='arms',
    fixed_k=None,
    fixed_alpha=None,
    max_n_cols=4,
    cmap=None,
    panel_size=(3.0, 3.0),
    suptitle=None,
    shared_colorbar=True,
    plot_info_seeker=True,
    temp=1.0,
    show_glyph=False,
    glyph_labels=False,
    action_colors=None,
):
    """Plot 2D heatmaps of a per-(history, t) metric over an (ell, y_axis) grid.
    Returns one figure per trial t; each figure has a grid of panels for that
    trial's histories.

    `y_axis` chooses what varies down the y-axis:
      - 'alpha' (default): one row per Dirichlet concentration alpha, at the
        single sampling cost `fixed_k`.
      - 'k': one row per sampling cost k, at the single concentration
        `fixed_alpha` — i.e. how a fixed-ell agent's preference shifts as the
        cost of sampling changes.
    The variable not on the y-axis is sliced to a single value (`fixed_k` /
    `fixed_alpha`); if left None it defaults to 0.0 when present, else the
    smallest value, so the pivot never silently averages over it.

    `metric` chooses the heat:
      - 'arms' (default; 'p_diff' is an alias): p_0 - p_1, symmetric
        diverging scale.
      - 'p_terminate': P(terminate), sequential scale.
      - 'rooms': each history's softmax(current_emp / temp) across all the
        histories in `df_curves` sharing that (y, ell) cell -- the choice
        between rooms, as in `plot_emp_curves(y='p')`. The info-seeker strip
        shows softmax(current_info / temp). Filter `df_curves` to the rooms
        being compared (and one horizon / cost) first. With exactly two
        rooms, p(second) = 1 - p(first), so a single panel shows p(first)
        on a diverging scale centred on 0.5 (default cmap 'RdBu'); with
        `show_glyph` both rooms are drawn above it, the plotted ('left') one
        first, each underlined in the colour of its end of the colormap.

    With `show_glyph`, each panel has its history drawn as a glyph above it
    (see `history_glyph_artists`) in place of the history-string title;
    `glyph_labels` keeps the string as well, and `action_colors` colours the
    glyph tokens by action.

    Expected input: df_curves from enumerate_curves with ell, alpha and (for
    the k-sweep / cost slicing) k columns.

    Returns a dict mapping t -> (fig, axes_array) where axes_array is a 2D numpy
    array of axes for that trial's grid.
    """
    if 'history_str' not in df_curves.columns or len(df_curves) == 0:
        raise ValueError("df_curves is empty or missing 'history_str'")
    if y_axis not in ('alpha', 'k'):
        raise ValueError(f"unknown y_axis {y_axis!r}; expected 'alpha' or 'k'")
    if y_axis not in df_curves.columns:
        raise ValueError(f"df_curves missing {y_axis!r} column")

    user_cmap = cmap
    value_cols, info_cols, build_heat, cbar_label, symmetric, cmap = \
        _heatmap_metric_spec(metric, cmap)
    center = 0.
    ## ('rooms' info columns are only added below, by _add_room_softmax)
    if plot_info_seeker and metric != 'rooms':
        plot_info_seeker = all(c in df_curves.columns for c in info_cols)

    ## the variable NOT on the y-axis is fixed to a single slice so the pivot
    ## (which aggregates with 'first') never silently collapses it.
    slice_col = 'k' if y_axis == 'alpha' else 'alpha'
    requested = fixed_k if y_axis == 'alpha' else fixed_alpha
    if slice_col in df_curves.columns:
        slice_vals = sorted(v for v in df_curves[slice_col].dropna().unique())
        ## default to the lowest value present; otherwise use the requested one.
        slice_val = requested if requested is not None else (
            slice_vals[0] if slice_vals else None)
        if slice_val is not None:
            df_curves = df_curves[df_curves[slice_col] == slice_val]
            if len(df_curves) == 0:
                raise ValueError(f"no rows with {slice_col} == {slice_val!r}")
        slice_note = f'{slice_col} = {slice_val}'
    else:
        slice_note = None

    if metric == 'rooms':
        df_curves = _add_room_softmax(df_curves, y_axis, temp)
        if plot_info_seeker:
            plot_info_seeker = 'info_p_room' in df_curves.columns

    ## two rooms: p(B) = 1 - p(A), so plot a single panel of p(A) on a
    ## diverging scale centred on 0.5 (each end of the colormap is a room)
    room_pair = None
    if metric == 'rooms':
        rooms = (df_curves[['t', 'history_str']].drop_duplicates()
                 .sort_values(['t', 'history_str'])['history_str'].tolist())
        if len(rooms) == 2:
            room_pair = rooms
            df_curves = df_curves[df_curves['history_str'] == rooms[0]]
            symmetric, center = True, 0.5
            cmap = 'RdBu' if user_cmap is None else user_cmap
            cbar_label = 'p(left room)' if show_glyph else f'p({rooms[0]})'

    y_label = 'α' if y_axis == 'alpha' else 'k'

    ## 'arms' / 'p_terminate' compare arms within a history, so get one
    ## figure per trial; 'rooms' compares across histories (possibly from
    ## different trials), so all of them share one figure (key None)
    panels_by_t = {}
    for t, history_str in (df_curves[['t', 'history_str']]
                           .drop_duplicates()
                           .sort_values(['t', 'history_str'])
                           .itertuples(index=False, name=None)):
        key = None if metric == 'rooms' else int(t)
        panels_by_t.setdefault(key, []).append(history_str)

    ts = list(panels_by_t) if metric == 'rooms' else sorted(panels_by_t)

    ## glyph row height as a fraction of the heat panel height
    glyph_frac = 0.45 if show_glyph else 0.
    ## gap between heat panel and info-seeker strip (fraction of mean axis width)
    info_gap = 0.06
    panel_h = panel_size[1] * (1 + glyph_frac)
    figs_by_t = {}

    for t in ts:
        ncols = min(max_n_cols, len(panels_by_t[t]))

        # Calculate vmin/vmax based on shared_colorbar setting
        if shared_colorbar:
            # Shared colorbar: normalize across all histories in this figure.
            # build_heat works on the raw trial frame too (plain column access).
            df_t = df_curves if t is None else df_curves[df_curves['t'] == t]
            vmin, vmax = _heatmap_limits(build_heat(df_t, value_cols), symmetric, center)
        else:
            # Per-history colorbars: will compute for each history in the loop
            vmin = None
            vmax = None

        histories = panels_by_t[t]
        n_p = len(histories)
        nr = (n_p + ncols - 1) // ncols
        ## fixed margins (inches), with room on the right for a shared
        ## colorbar, so every panel gets the same size
        m_left, m_right, m_bottom, m_top = 0.7, (1.1 if shared_colorbar else 0.3), 0.6, 0.7
        figsize = (panel_size[0] * ncols + m_left + m_right,
                   nr * panel_h + m_bottom + m_top)

        fig = plt.figure(figsize=figsize, constrained_layout=False)
        outer = fig.add_gridspec(
            nr, ncols,
            left=m_left / figsize[0], right=1 - m_right / figsize[0],
            bottom=m_bottom / figsize[1], top=1 - m_top / figsize[1],
            wspace=0.35 if shared_colorbar else 0.6, hspace=0.45)
        axes = np.empty((nr, ncols), dtype=object)
        info_axes = np.empty((nr, ncols), dtype=object)
        glyph_axes = np.empty((nr, ncols), dtype=object)
        for i in range(nr):
            for j in range(ncols):
                if show_glyph:
                    inner = outer[i, j].subgridspec(
                        2, 2, width_ratios=[20, 1], height_ratios=[glyph_frac, 1],
                        wspace=info_gap, hspace=0.12 if glyph_labels else 0.05)
                    glyph_axes[i, j] = fig.add_subplot(inner[0, 0])
                    ax_main = fig.add_subplot(inner[1, 0])
                    ax_info = fig.add_subplot(inner[1, 1], sharey=ax_main)
                else:
                    inner = outer[i, j].subgridspec(1, 2, width_ratios=[20, 1], wspace=info_gap)
                    ax_main = fig.add_subplot(inner[0])
                    ax_info = fig.add_subplot(inner[1], sharey=ax_main)
                axes[i, j] = ax_main
                info_axes[i, j] = ax_info

        ax_flat = axes.flat
        info_flat = info_axes.flat
        glyph_flat = glyph_axes.flat

        for i, history_str in enumerate(histories):
            ax = ax_flat[i]
            ax_info = info_flat[i]
            if show_glyph and room_pair is not None:
                _draw_room_pair_glyphs(glyph_flat[i], room_pair, cmap,
                                       action_colors=action_colors,
                                       labels=glyph_labels)
            elif show_glyph:
                plot_history_glyph(history_str, ax=glyph_flat[i],
                                   action_colors=action_colors,
                                   title=history_str if glyph_labels else None)
            sub = df_curves[df_curves['history_str'] == history_str]
            if t is not None:
                sub = sub[sub['t'] == t]

            if len(sub) == 0:
                ax.text(0.5, 0.5, 'no data', ha='center', va='center',
                        transform=ax.transAxes, color='grey', fontsize=10)
                ax.set_title(history_str, fontsize=8)
                ax_info.set_visible(False)
                continue

            pivot_cols = value_cols + (info_cols if plot_info_seeker else [])
            pivot = sub.pivot_table(index=y_axis, columns='ell',
                                    values=pivot_cols, aggfunc='first')
            if pivot.empty or value_cols[0] not in pivot.columns:
                ax.text(0.5, 0.5, 'pivot error', ha='center', va='center',
                        transform=ax.transAxes, color='grey', fontsize=10)
                ax.set_title(history_str, fontsize=8)
                ax_info.set_visible(False)
                continue

            heat = build_heat(pivot, value_cols)
            ells = pivot[value_cols[0]].columns.values
            ys = pivot[value_cols[0]].index.values

            # Compute per-history vmin/vmax if not using shared colorbar
            if not shared_colorbar:
                hist_vmin, hist_vmax_final = _heatmap_limits(heat, symmetric, center)
            else:
                hist_vmin = vmin
                hist_vmax_final = vmax

            pm = ax.pcolormesh(ells, ys, heat, cmap=cmap, vmin=hist_vmin, vmax=hist_vmax_final,
                               shading='auto')
            ax.set_xscale('log')
            # Set x-axis ticks to show each decade
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=15))
            if not show_glyph:
                ax.set_title(history_str if room_pair is None
                             else f'{room_pair[0]}  vs  {room_pair[1]}', fontsize=8)

            if i % ncols == 0:
                ax.set_ylabel(y_label)
            if i // ncols == nr - 1:
                ax.set_xlabel(r'$\ell$')
            ax.grid(alpha=0.25, which='both')

            # Plot info-seeker panel (vertical bar)
            if plot_info_seeker and all(c in pivot.columns for c in info_cols):
                info_heat = build_heat(pivot, info_cols)
                # Average across ell (should be constant for info_p)
                info_col = info_heat.mean(axis=1, keepdims=True)
                im = ax_info.imshow(info_col, aspect='auto', cmap=cmap, vmin=hist_vmin, vmax=hist_vmax_final,
                                    extent=[0, 1, ys[0], ys[-1]], origin='lower', interpolation='none')
                ax_info.tick_params(labelleft=False, labelbottom=False)
                if i // ncols == nr - 1:
                    ax_info.set_xlabel('info-seeker', fontsize=7, rotation=90, labelpad=5)

                # Add per-panel colorbar if not using shared colorbar
                if not shared_colorbar:
                    fig.colorbar(im, ax=ax_info, label=cbar_label, pad=0.02, aspect=20)
            else:
                ax_info.set_visible(False)
                # If not plotting info-seeker but using per-panel colorbars, add colorbar to main axis
                if not shared_colorbar:
                    fig.colorbar(pm, ax=ax, label=cbar_label, pad=0.02)

        for j in range(n_p, nr * ncols):
            ax_flat[j].set_visible(False)
            info_flat[j].set_visible(False)
            if show_glyph:
                glyph_flat[j].set_visible(False)

        # Add a single shared colorbar for the entire trial in its own axis in
        # the reserved right margin, spanning the heat panels' vertical extent
        if shared_colorbar:
            norm = plt.Normalize(vmin=vmin, vmax=vmax)
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            top = axes[0, -1].get_position().y1
            bottom = axes[-1, 0].get_position().y0
            x0 = 1 - (m_right - 0.25) / figsize[0]
            cax = fig.add_axes([x0, bottom, 0.15 / figsize[0], top - bottom])
            fig.colorbar(sm, cax=cax, label=cbar_label)

        title_bits = ['rooms' if t is None else f't = {t}']
        if slice_note is not None:
            title_bits.append(slice_note)
        title = '  |  '.join(title_bits)
        if suptitle is not None:
            title = f'{suptitle}  |  {title}'
        fig.suptitle(title, fontsize=12, fontweight='bold')
        figs_by_t[t] = (fig, axes)

    if metric == 'rooms':
        return figs_by_t[None]
    return figs_by_t


## display names for fitted model / participant groups
MODEL_TITLES = {
    'emp_lo': r'$\ell < 1$',
    'emp_hi': r'$\ell > 1$',
    'info': 'Info-seeker',
}


def plot_pair_choices(df, id_col='id', max_n_cols=4, panel_size=(2.4, 2.4),
                      show_glyph=True, glyph_labels=False, action_colors=None,
                      cmap='RdBu', order='trial', suptitle=None, seed=0,
                      df_curves=None, beta=1.0, show_info=True, log_x=True,
                      curve_width=1.0, curve_rooms='both', group_col='best_model',
                      group_colors=None):
    """Participants' choices on each pair of histories (rooms), one panel per
    `history_str_pair`. Expects the choice table from
    `load_data_rooms.load_directory(...)['choice']`: one row per choice with
    `history_str_0`, `history_str_1`, `history_str_pair` and `chosen_option`
    (0 / 1).

    Each panel shows P(choose history_str_0) -- the 'left' room: one dot per
    participant (their mean over repeats of that pair), coloured by `cmap`,
    and the group mean +- SEM across participants in black. With
    `show_glyph`, both rooms' glyphs are drawn above the panel (left room
    first), each underlined in the colour of its end of `cmap`, matching the
    dot colours (p = 1 -> left room).

    With `df_curves` (from `enumerate_curves`, filtered to a single alpha /
    horizon / cost, as for `plot_emp_curves`), each panel gets a second axis
    to the right, sharing the y-axis, drawn by `plot_emp_curves(y='p')` on
    the pair's two rooms: each room's softmax(beta * current_emp) vs ell, and
    with `show_info` its info-seeker softmax(beta * current_info) dashed. The
    curves are coloured like the glyph underlines (left room = top of
    `cmap`). `curve_width` is that axis's width as a multiple of
    panel_size[0] (the data axis shrinks to half width).

    With two rooms P(right) = 1 - P(left), so the y-axis is shared with the
    data either way; `curve_rooms` picks what the model axis shows:
      - 'both' (default, as in `plot_emp_curves`): both rooms' curves, each
        with its data mean +- SEM band in its colour (right at 1 - mean).
      - 'left': only the left room's curve, info line and data band, so every
        line on the axis is P(choose left room), like the dots.

    Within each pair the room with more presses (`n_presses_0/1`) is the
    left room, as in `plot_choice_vectors`, so P(choose left room) =
    P(chose more presses). If `group_col` (default 'best_model') is in `df`,
    each participant's dot is coloured by their group (`group_colors`, a
    {group: colour} dict; default emp_lo orange, emp_hi purple, info brown, others pink / grey /
    olive; red, blue and green are avoided as the glyph tokens use them)
    instead of by `cmap`, with a legend. Each group then gets its own
    (jittered) column within the panel, with that group's mean +- SEM in its
    colour (instead of the black mean over all participants).

    `order` sets the panel order: 'trial' (by trial_id) or 'p' (by group mean
    P(choose left room), highest first).

    Returns (fig, axes): axes is (n_rows, n_cols) of data axes, or with
    `df_curves` (n_rows, n_cols, 2) with [..., 0] data and [..., 1] model.
    """
    if order not in ('trial', 'p'):
        raise ValueError(f"order must be 'trial' or 'p', got {order!r}")
    if curve_rooms not in ('both', 'left'):
        raise ValueError(f"curve_rooms must be 'both' or 'left', got {curve_rooms!r}")
    ## left room = the one with more presses (ties keep history_str_0 left);
    ## p0 = P(choose left room)
    swap = (df['n_presses_1'] > df['n_presses_0']).to_numpy()
    chosen = df['chosen_option'].astype(float).to_numpy()
    d = df.assign(h_left=np.where(swap, df['history_str_1'], df['history_str_0']),
                  h_right=np.where(swap, df['history_str_0'], df['history_str_1']),
                  p0=np.where(swap, chosen, 1 - chosen))
    has_groups = group_col is not None and group_col in d.columns
    agg = {'p0': 'mean'}
    if has_groups:
        agg[group_col] = 'first'
    per_subj = d.groupby(['trial_id', id_col]).agg(agg).reset_index()
    stats = (per_subj.groupby('trial_id')['p0']
             .agg(['mean', 'sem', 'count'])
             .join(d.groupby('trial_id')[['h_left', 'h_right']].first())
             .reset_index())
    if order == 'p':
        stats = stats.sort_values('mean', ascending=False)
    else:
        stats = stats.sort_values('trial_id')

    if has_groups:
        ## MODEL_TITLES' models first, in its order, then any others
        present = per_subj[group_col].dropna().unique()
        groups = ([g for g in MODEL_TITLES if g in present]
                  + sorted(g for g in present if g not in MODEL_TITLES))
        ## avoid red / blue / green, which the room glyphs' tokens use
        defaults = {'emp_lo': 'tab:orange', 'emp_hi': 'tab:purple', 'info': 'tab:brown'}
        ## the rest of tab10 minus its blue, orange, green, red, purple, brown, cyan
        tab = iter([c for i, c in enumerate(plt.get_cmap('tab10').colors)
                    if i in (6, 7, 8)] * 5)
        group_colors = {**{g: defaults[g] if g in defaults else next(tab)
                           for g in groups},
                        **(group_colors or {})}
        ## participants without a group: grey, in a last column
        if per_subj[group_col].isna().any():
            groups = groups + [None]
            group_colors[None] = '0.6'
        ## one column per group over x in [-0.45, 0.45]; dots jittered within
        ## +-35% of their column's width
        col_w = 0.9 / len(groups)
        col_x = {g: -0.45 + col_w * (i + 0.5) for i, g in enumerate(groups)}

    has_curves = df_curves is not None
    if has_curves:
        curve_hists = set(df_curves['history_str'])
        show_info = show_info and 'current_info' in df_curves.columns
    
    n_p = len(stats)
    ncols = min(max_n_cols, n_p)
    nr = (n_p + ncols - 1) // ncols
    glyph_frac = 0.45 if show_glyph else 0.
    panel_h = panel_size[1] * (1 + glyph_frac)
    cell_w = panel_size[0] * ((0.5 + curve_width) if has_curves else 1.)
    m_left, m_right = 0.7, 0.3
    fig_w = cell_w * ncols + m_left + m_right
    ## legend entries (see the fig.legend below), wrapped to fit the width at
    ## ~2 inches per entry; the top margin grows with its rows
    n_leg = (((6 if curve_rooms == 'both' else 4) - (0 if show_info else 1)
              if has_curves else 0)
             + (len(groups) if has_groups else 0))
    leg_ncol = max(1, min(n_leg, int(fig_w // 2.1)))
    leg_rows = -(-n_leg // leg_ncol) if n_leg else 0
    m_bottom = 0.6 if has_curves else 0.3
    m_top = 0.6 + 0.22 * leg_rows if n_leg else 0.7
    figsize = (fig_w,
               nr * panel_h + m_bottom + m_top)
    fig = plt.figure(figsize=figsize)
    outer = fig.add_gridspec(
        nr, ncols,
        left=m_left / figsize[0], right=1 - m_right / figsize[0],
        bottom=m_bottom / figsize[1], top=1 - m_top / figsize[1],
        wspace=0.2 if has_curves else 0.3,
        hspace=(0.3 if has_curves else 0.15) if show_glyph else 0.6)
    axes = np.empty((nr, ncols), dtype=object)
    curve_axes = np.empty((nr, ncols), dtype=object)
    glyph_axes = np.empty((nr, ncols), dtype=object)
    for i in range(nr):
        for j in range(ncols):
            n_sub = 2 if has_curves else 1
            inner = outer[i, j].subgridspec(
                2 if show_glyph else 1, n_sub,
                height_ratios=[glyph_frac, 1] if show_glyph else None,
                width_ratios=[0.5, curve_width] if has_curves else None,
                hspace=0.12 if glyph_labels else 0.05, wspace=0.08)
            row = 1 if show_glyph else 0
            if show_glyph:
                glyph_axes[i, j] = fig.add_subplot(inner[0, :])
            axes[i, j] = fig.add_subplot(inner[row, 0])
            if has_curves:
                curve_axes[i, j] = fig.add_subplot(inner[row, 1], sharey=axes[i, j])

    cm = plt.get_cmap(cmap)
    rng = np.random.default_rng(seed)
    for k, row in enumerate(stats.itertuples(index=False)):
        ax = axes.flat[k]
        h0, h1 = row.h_left, row.h_right
        sem = row.sem if np.isfinite(row.sem) else 0.
        subj = per_subj.loc[per_subj['trial_id'] == row.trial_id]
        if has_groups:
            for g in groups:
                ps = subj.loc[subj[group_col].isna() if g is None
                              else subj[group_col] == g, 'p0'].to_numpy()
                if len(ps) == 0:
                    continue
                xs = col_x[g] + rng.uniform(-0.35, 0.35, len(ps)) * col_w
                ax.scatter(xs, ps, color=group_colors[g], s=18,
                           edgecolors='0.3', linewidths=0.3, alpha=0.6, zorder=2)
                g_sem = ps.std(ddof=1) / np.sqrt(len(ps)) if len(ps) > 1 else 0.
                ax.errorbar(col_x[g], ps.mean(), yerr=g_sem, fmt='o',
                            color=group_colors[g], mec='k', mew=0.8, ms=6,
                            ecolor='k', elinewidth=1.2, capsize=3, zorder=3)
        else:
            ps = subj['p0'].to_numpy()
            xs = rng.uniform(-0.25, 0.25, len(ps))
            ax.scatter(xs, ps, c=cm(ps), s=22, edgecolors='0.3', linewidths=0.4,
                       alpha=0.85, zorder=2)
            ax.errorbar(0, row.mean, yerr=sem, fmt='o', color='k', ms=7,
                        capsize=4, lw=1.5, zorder=3)
        ax.axhline(0.5, color='0.4', linestyle='--', linewidth=1, zorder=1)
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks([])
        ax.grid(alpha=0.25, axis='y')
        if k % ncols == 0:
            ax.set_ylabel('P(choose left room)' if show_glyph
                          else 'P(choose more presses)')
        if show_glyph:
            _draw_room_pair_glyphs(glyph_axes.flat[k], (h0, h1), cmap,
                                   action_colors=action_colors,
                                   labels=glyph_labels)
        else:
            ax.set_title(f'{h0} | {h1}', fontsize=8, loc='left')

        if has_curves:
            cax = curve_axes.flat[k]
            ## data band per room shown, in that room's colour: left at the
            ## mean, right mirrored at 1 - mean (P(right) = 1 - P(left))
            bands = [(row.mean, cm(1.0))]
            if curve_rooms == 'both':
                bands.append((1 - row.mean, cm(0.0)))
            for m, c in bands:
                cax.axhspan(m - sem, m + sem, color=c, alpha=0.15, lw=0, zorder=1)
                cax.axhline(m, color=c, lw=0.8, alpha=0.6, zorder=1.2)
            if h0 in curve_hists and h1 in curve_hists:
                sub = df_curves[df_curves['history_str'].isin([h0, h1])]
                ## plot_emp_curves colours its histories cmap(0), cmap(1) in
                ## (t, history_str) order; flip the cmap when needed so the
                ## left room gets cmap(1), as in its glyph underline
                first = (sub[['t', 'history_str']].drop_duplicates()
                         .sort_values(['t', 'history_str'])['history_str'].iloc[0])
                plot_emp_curves(sub, y='p', beta=beta, log_x=log_x,
                                cmap=cm.reversed() if first == h0 else cm,
                                history_repr='none', show_info=show_info, ax=cax)
                cax.set_ylabel('')
                if curve_rooms == 'left':
                    ## drop the right room's curve and info line: both are
                    ## just 1 - the left room's
                    for line in list(cax.lines):
                        if same_color(line.get_color(), cm(0.0)):
                            line.remove()
            else:
                cax.text(0.5, 0.5, 'not in df_curves', ha='center', va='center',
                         transform=cax.transAxes, color='grey', fontsize=8)
                cax.set_xlabel(r'$\ell$')
            cax.tick_params(labelleft=False)
            cax.tick_params(axis='x', labelsize=7)
            cax.xaxis.label.set_fontsize(8)

    for k in range(n_p, nr * ncols):
        axes.flat[k].set_visible(False)
        if show_glyph:
            glyph_axes.flat[k].set_visible(False)
        if has_curves:
            curve_axes.flat[k].set_visible(False)

    handles, labels = [], []
    if has_groups:
        for g in groups:
            handles.append(Line2D([], [], ls='none', marker='o', ms=6,
                                  mfc=group_colors[g], mec='0.3', mew=0.4))
            labels.append('no best model' if g is None
                          else f'{MODEL_TITLES.get(g, g)} ppts')
    if has_curves:
        rooms = [('left', cm(1.0))] + ([('right', cm(0.0))] if curve_rooms == 'both' else [])
        for name, c in rooms:
            handles.append(Line2D([], [], color=c, lw=1.5))
            labels.append(f'{name} room: model')
        for name, c in rooms:
            handles.append(Rectangle((0, 0), 1, 1, color=c, alpha=0.3))
            labels.append(f'{name} room: data mean $\\pm$ SEM')
        if show_info:
            handles.append(Line2D([], [], color='0.3', ls='--', lw=1.2))
            labels.append('info-seeker')
        handles.append(Line2D([], [], color='none'))
        labels.append(r'model: softmax($\beta$ emp), $\beta$ = ' + f'{beta:g}')
    if handles:
        ## centred under the title
        fig.legend(handles, labels, loc='upper center', ncol=leg_ncol,
                   fontsize=8, framealpha=0.9,
                   bbox_to_anchor=(0.5, 1 - 0.4 / figsize[1]))

    fig.suptitle('room choices' if suptitle is None else suptitle,
                 fontsize=12, fontweight='bold', y=1 - 0.1 / figsize[1], va='top')
    if has_curves:
        axes = np.stack([axes, curve_axes], axis=-1)
    return fig, axes


def plot_choice_vectors(df, group_col='best_model', groups=None, exclude=('emp',),
                        data_col='chose_more_presses',
                        model_col='p_chose_more_presses_m*', id_col='id',
                        show_pairs=False, glyph_labels=False, action_colors=None,
                        cmap='RdBu', trial_height=0.6, col_width=0.6,
                        cbar_label='p(chose more sampled)'):
    """Per-trial mean human vs model choice probability for groups of
    participants (e.g. by best-fitting model), side by side: each group gets a
    Human and a Model column, each a single column of cells (one per
    `trial_id`) on a shared 0-1 colour scale, headed by the group size and
    the human-model correlation across trials.

    With `show_pairs`, a column on the far left shows each trial's pair of
    rooms (via `_draw_room_pair_glyphs`), aligned with the cells. The room
    with more presses is drawn first and underlined in the top colour of
    `cmap`, i.e. the colour of p(chose more sampled) = 1.

    Returns (fig, axs): axs is (n_groups, 2) heatmap axes ([:, 0] Human,
    [:, 1] Model), plus the pair axis as a third return value when
    `show_pairs`.
    """
    if groups is None:
        groups = [g for g in df[group_col].dropna().unique() if g not in exclude]
    trials = np.sort(df['trial_id'].unique())
    n_t = len(trials)

    if show_pairs:
        ## one pair per trial_id; order the rooms (more presses, fewer presses)
        first = df.groupby('trial_id')[['history_str_0', 'history_str_1',
                                        'n_presses_0', 'n_presses_1']].first()
        swap = first['n_presses_1'] > first['n_presses_0']
        pairs = {t: ((r.history_str_1, r.history_str_0) if swap[t]
                     else (r.history_str_0, r.history_str_1))
                 for t, r in first.iterrows()}
        
    ## one subfigure per group (plus the pair column), so each group can carry
    ## its own header over its Human / Model pair
    ## (and a last one for the colour bar, so every group gets the same width)
    widths = (([2.3 * trial_height + 0.6] if show_pairs else [])
              + [2 * col_width + 0.3] * len(groups) + [0.9])
    fig = plt.figure(layout='constrained',
                     figsize=(sum(widths) + 0.4, n_t * trial_height + 1.2))
    sfigs = np.atleast_1d(fig.subfigures(1, len(widths), width_ratios=widths, wspace=0.02))

    axs = np.empty((len(groups), 2), dtype=object)
    for i, g in enumerate(groups):
        sf = sfigs[i + show_pairs]
        sub = df.loc[df[group_col] == g]
        vecs = sub.groupby('trial_id')[[data_col, model_col]].mean().reindex(trials)
        ## correlate the (n_trials x 2) matrices [p, 1 - p], so r doesn't
        ## depend on which room of each pair p refers to; ties (NaN) dropped
        hm = vecs.dropna().to_numpy()
        corr = np.corrcoef(np.r_[hm[:, 0], 1 - hm[:, 0]],
                           np.r_[hm[:, 1], 1 - hm[:, 1]])[0, 1]
        sf.suptitle(f'{sub[id_col].nunique()} {MODEL_TITLES.get(g, g)} ppts\n(r = {corr:.2f})', fontsize=10)

        axs[i] = sf.subplots(1, 2, sharey=True)
        for j, (col, title) in enumerate([(data_col, 'Human'), (model_col, 'Model')]):
            ax = axs[i, j]
            im = ax.imshow(vecs[[col]].to_numpy(), aspect='auto', cmap=cmap,
                           vmin=0, vmax=1, interpolation='nearest',
                           
                           )
            ax.set_xticks([])
            ax.set_yticks(range(n_t), trials, fontsize=7)
            if not (i == 0 and j == 0 and not show_pairs):
                ax.tick_params(left=False, labelleft=False)
            ax.set_title(title, fontsize=9)
    if not show_pairs:
        axs[0, 0].set_ylabel('Trial ID')

    cax = sfigs[-1].subplots()
    cax.axis('off')
    sfigs[-1].colorbar(im, ax=cax, label=cbar_label, shrink=0.6, fraction=0.3)

    if not show_pairs:
        return fig, axs

    sf = sfigs[0]
    sf.suptitle('more vs fewer\npresses', fontsize=10)
    gax = sf.subplots()
    gax.set_title(' ', fontsize=9)  # match the heatmaps' title height
    gax.set_xticks([])
    gax.set_yticks((n_t - 0.5 - np.arange(n_t)) / n_t, trials, fontsize=7)
    gax.set_ylim(0, 1)
    gax.set_yticks([])
    for s in gax.spines.values():
        s.set_visible(False)
    for k, t in enumerate(trials):
        ## inset k spans heatmap row k (row 0 at the top)
        iax = gax.inset_axes([0, 1 - (k + 1) / n_t, 1, 1 / n_t])
        _draw_room_pair_glyphs(iax, pairs[t], cmap, action_colors=action_colors,
                               labels=glyph_labels)
    return fig, axs, gax


def plot_pareto(x,y,idx, axis_labels):
    fx, fy = x[idx], y[idx]
    o = np.argsort(fx)                        # left to right for plotting
    fx, fy = fx[o], fy[o]

    fig, ax = plt.subplots(figsize=(7,6))
    h = ax.hist2d(x, y, bins=500, norm=LogNorm(), cmap="viridis")
    fig.colorbar(h[3], ax=ax, label="points per bin")

    ax.plot(fx, fy, drawstyle="steps-pre", color="red", lw=1.5)
    ax.scatter(fx, fy, color="red", s=15, zorder=3)

    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_title(f"Pareto front ({len(fx)} points of {len(x):,})")
    ax.legend()
    plt.show()


def plot_ell_weighting(df_fits, mode='best', agent_types=('emp_lo', 'emp_hi'),
                       compare_models=None, metric='BIC', emp_type='emp',
                       colors=None, id_col='id', n_grid=201,
                       figsize=(4.5, 4.5), ax=None):
    """Plot each participant's fitted probability weighting, p -> p**ell,
    with p = p_max(k|h) on the x-axis, split into two groups (red = low ell,
    blue = high ell by default). `mode` sets how participants are grouped:

    - 'best': for each model in `agent_types` (default emp_lo / emp_hi),
      plot the ell fitted under that model for participants it fits best,
      i.e. lowest `metric` among `compare_models` (default: `agent_types`
      themselves, so each participant goes to whichever fits them better).
    - 'emp': plot every participant's ell fitted under the single
      `emp_type` model (default 'emp'), grouped by whether that ell is
      < 1 (red) or >= 1 (blue).

    One thin, translucent line per participant, plus a thick line for each
    group mean in the same colour. The group mean uses the geometric mean of
    ell, exp(mean(log ell)), since ell is fit in log space and this keeps the
    mean curve a member of the p**ell family. ell < 1 bows the curve above
    the identity (concave: small probabilities inflated); ell > 1 bows it
    below (convex). The identity (ell = 1) is drawn dashed for reference.
    Returns (fig, ax).
    """
    if colors is None:
        colors = {'lo': 'red', 'hi': 'blue'}

    ## groups: list of (label, colour, ells)
    if mode == 'best':
        if compare_models is None:
            compare_models = agent_types
        d = df_fits.loc[df_fits['agent_type'].isin(compare_models)]
        best = d.loc[d.groupby(id_col)[metric].idxmin()]
        groups = [(m, colors[['lo', 'hi'][i]],
                   best.loc[best['agent_type'] == m, 'ell'].dropna().to_numpy(float))
                  for i, m in enumerate(agent_types)]
    elif mode == 'emp':
        ells = (df_fits.loc[df_fits['agent_type'] == emp_type]
                .drop_duplicates(subset=id_col)['ell'].dropna().to_numpy(float))
        groups = [(fr'{emp_type}, $\ell < 1$', colors['lo'], ells[ells < 1]),
                  (fr'{emp_type}, $\ell \geq 1$', colors['hi'], ells[ells >= 1])]
    else:
        raise ValueError(f"mode must be 'best' or 'emp', got {mode!r}")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    p = np.linspace(0, 1, n_grid)
    ax.plot(p, p, 'k--', lw=1, label=r'$\ell = 1$')

    for label, c, ells in groups:
        if len(ells) == 0:
            continue
        for ell in ells:
            ax.plot(p, p ** ell, color=c, lw=0.8, alpha=0.25)
        ell_mean = np.exp(np.mean(np.log(ells)))
        ax.plot(p, p ** ell_mean, color=c, lw=3,
                label=fr'{label}: $\bar\ell$ = {ell_mean:.2f} (n = {len(ells)})')

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$p_{\max}(k \mid h)$')
    ax.set_ylabel(r'$p_{\max}(k \mid h)^{\ell}$')
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    return fig, ax
