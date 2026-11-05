"""Localize grokking when the two change-time estimates remain stable."""
from copy import deepcopy
import numpy as np
from .change_points import _steps, fit_change_point
from .localization import locate_grokking, _aligned_values, _real_observed_values
from .stability import StableIntervalTracker


def _membership(interval, reference, available_at):
    time = reference['time']
    if interval is None:
        return {'status':'unresolved','inside_interval':None,'grokking_time':None,
                'reason':'no_current_stable_interval'}
    if time is None:
        return {'status':'unresolved','inside_interval':None,'grokking_time':None,
                'reason':'reference_unavailable'}
    required_at = reference['confirmed_at'] if reference['confirmed_at'] is not None else time
    if available_at is None or required_at > available_at:
        return {'status':'unresolved','inside_interval':None,'grokking_time':None,
                'reason':'reference_not_yet_observed'}
    inside = bool(interval[0] < time < interval[1])
    return {'status':'inside' if inside else 'outside','inside_interval':inside,
            'grokking_time':time,'reason':'inside_interval' if inside else 'outside_interval'}


def _annotate_stable_intervals(stability, reference_report):
    """Apply a reference only after reference-blind stability selection."""
    observed_at = stability['observed_at']
    reference = reference_report['reference']
    episodes = []
    for original in stability['episodes']:
        episode = deepcopy(original)
        # The score of an episode always uses the bounds at its confirmation.
        episode['interval'] = episode['initial_interval'].copy()
        episode.update(_membership(episode['interval'],reference,observed_at))
        episode['at_confirmation'] = _membership(episode['interval'],reference,episode['confirmed_at'])
        episodes.append(episode)
    first = deepcopy(episodes[0]) if episodes else None
    current = None
    if stability['current_interval'] is not None:
        current = deepcopy(episodes[-1])
        current['interval'] = stability['current_interval'].copy()
        current.update(_membership(current['interval'],reference,observed_at))
    membership = (_membership(None,reference,observed_at) if current is None else
                  {k:current[k] for k in ('status','inside_interval','grokking_time','reason')})
    return {
        'analysis':'stable_localization','observed_at':observed_at,
        'config':deepcopy(stability['config']),
        'cadence_steps':stability['cadence_steps'],
        'resolved_tolerance_steps':stability['resolved_tolerance_steps'],
        'stability_status':stability['status'],'stability_reason':stability['reason'],
        'first':first,'current':current,'episodes':episodes,
        'reference':deepcopy(reference),**membership,
        'kk':deepcopy(reference_report['kk']),'qk':deepcopy(reference_report['qk']),
        'selection_uses_reference':False,'prediction_enabled':False,
    }


def locate_stable_grokking(steps, kk, qk, *, config=None, until=None,
                           grokking_time=None, test_accuracy=None, accuracy_steps=None,
                           accuracy_threshold=.9, accuracy_count=3, accuracy_cadence=100,
                           min_segment=10):
    """Replay available observations and check each stable, ordered interval.

    No total training length is required. ``until`` optionally limits the
    available prefix. Defaults require twenty consecutive valid ordered fits,
    each change-time range within two observation intervals. Later cumulative
    drift closes the episode. Missing measurements and cadence gaps interrupt
    persistence. No prototype prediction, gain or direction gates apply.

    ``first`` permanently identifies the earliest qualifying episode, even
    when it misses Tg or closes. Its membership uses its initial interval.
    ``current`` uses the latest bounds of an active episode, or is None.
    ``episodes`` includes all confirmations and closures. Each episode has
    ``at_confirmation`` (what the available reference says then) and a status
    evaluated with the reference available now. Accuracy/Tg never selects or
    changes the intervals. Status describes membership, not future prediction.
    """
    base = locate_grokking(
        steps,kk,qk,horizon=until,grokking_time=grokking_time,
        test_accuracy=test_accuracy,accuracy_steps=accuracy_steps,
        accuracy_threshold=accuracy_threshold,accuracy_count=accuracy_count,
        accuracy_cadence=accuracy_cadence,min_segment=min_segment,
    )
    t = _steps(steps)
    mask = t <= base['horizon'] if base['horizon'] is not None else np.zeros(t.shape,dtype=bool)
    values = {name:np.asarray(_real_observed_values(
        _aligned_values(v,t,name)[mask],name),dtype=float) for name,v in [('kk',kk),('qk',qk)]}
    t = t[mask]
    tracker = StableIntervalTracker(config)
    for i,step in enumerate(t):
        fits = {name:fit_change_point(t[:i+1],v[:i+1],min_segment=min_segment).to_dict()
                for name,v in values.items()}
        tracker.update(int(step),fits['kk'],fits['qk'],
                       kk_available=bool(np.isfinite(values['kk'][i])),
                       qk_available=bool(np.isfinite(values['qk'][i])))
    return _annotate_stable_intervals(tracker.report(),base)
