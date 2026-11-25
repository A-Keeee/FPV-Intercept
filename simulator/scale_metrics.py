"""Scale diagnostics/evaluation, kept separate from feedback and target truth."""
import math

import numpy as np

from .scale_estimation import REASONS
from .scale_sensor import project_box

SCALE_COLUMNS=['bbox_u_px','bbox_v_px','bbox_width_px','bbox_height_px','bbox_timestamp_s',
    'bbox_confidence','bbox_valid','bbox_truncated','bbox_full_visible','scale_sigma',
    'scale_gamma_w','scale_gamma_h','scale_gamma_std','optical_ttc_s','optical_ttc_valid',
    'scale_confidence','scale_reason','scale_update_count','scale_query_time_s',
    'ttc_factor','original_los_speed_mps','scale_desired_speed_mps','scale_prediction_risk',
    'scale_impossible_nodes','visual_gain_u','visual_gain_v','slack_u_0','slack_v_0',
    'slack_u_N','slack_v_N','box_half_u_0','box_half_v_0','box_half_u_N','box_half_v_N',
    'native_solve_ms','scale_var_log_w','scale_var_log_h','scale_var_gamma_w','scale_var_gamma_h']


def scale_row(controller, measurement, geometry):
    m=measurement;e=controller.last_estimate;s=controller.last_schedule
    fields=[m.u,m.v,m.width,m.height,m.timestamp,m.confidence,int(m.valid),int(m.truncated),int(geometry.full_visible)] if m else [0,0,0,0,-1,0,0,0,0]
    fields+=([e.sigma,e.gamma_w,e.gamma_h,e.gamma_std,e.ttc if e.ttc is not None else np.nan,
              int(e.valid),e.confidence,REASONS[e.reason],controller.estimator.updates,e.timestamp]
             if e else [0,0,0,0,np.nan,0,0,REASONS['uninitialized'],controller.estimator.updates,-1])
    fields+=([s.ttc_factor,s.los_speed,s.desired_speed,int(s.prediction_risk),int(np.count_nonzero(s.impossible_nodes)),
              *s.weight_gains.max(axis=0)] if s else [1,0,0,0,0,1,1])
    if controller.legacy:
        fields += [np.nan]*4  # legacy accumulator states are not instantaneous slack
    else:
        fields += [*controller.initial_state[16:18],*controller.prediction[-1,16:18]]
    fields += ([*s.half_extents[0],*s.half_extents[-1]] if s else [0]*4)
    fields += [controller.backend.solve_ms]
    fields += list(np.diag(e.covariance)) if e and e.covariance is not None else [np.nan]*4
    return fields


def evaluate_boxes(result):
    """Post-run truth evaluation. No result is passed back to any controller.

    Physical box visibility is sampled on the shared camera clock. Optical TTC
    reference is -Z/Zdot (not radial range/closing speed), matched to query time.
    """
    c=result.config;times=result.column('time_s');duration=float(times[-1])
    indices=np.unique(np.searchsorted(times,np.arange(int(duration*c['observer']['source_fps'])+1)/c['observer']['source_fps']))
    indices=indices[indices<len(times)]
    own=result.vector('self_');target=result.vector('target_')
    geometries=[project_box(own[i],target[i],tuple(result.column(k)[i] for k in ('roll','pitch','yaw')),
                           c['observer'],c['scale_sensor'],float(times[i])) for i in indices]
    sample_times=times[indices];weights=np.diff(sample_times,append=duration)
    full=np.array([g.full_visible for g in geometries]);truncated=np.array([g.truncated for g in geometries])
    def fraction(values):return float(np.sum(weights*values)/duration) if duration else float(values[0])
    metrics={'full_box_visible_fraction':fraction(full),'box_truncated_fraction':fraction(truncated),
             'bbox_sensor_shape':c['scale_sensor']['shape'],'bbox_evaluation_hz':c['observer']['source_fps']}
    if 'scale_query_time_s' not in result.columns:
        return metrics
    query=result.column('scale_query_time_s')
    unique=np.r_[True,np.diff(query)>1e-9] & (query>=0)
    solve_ms=result.column('solver_solve_ms')[unique]
    if len(solve_ms):
        metrics.update(solver_mean_ms=float(solve_ms.mean()),solver_p95_ms=float(np.percentile(solve_ms,95)),
                       solver_max_ms=float(solve_ms.max()),solver_over_50ms_fraction=float(np.mean(solve_ms>50)))
    depths=np.array([g.camera_depth for g in geometries])
    if len(sample_times)>1:
        zdot=np.gradient(depths,sample_times)
        gt=np.full(len(depths),np.nan)
        valid=(depths>c['observer']['near_clip']) & (zdot < -1e-6)
        gt[valid]=-depths[valid]/zdot[valid]
        gt_query=np.interp(query,sample_times,gt)
    else:gt_query=np.full(len(query),np.nan)
    errors=result.column('optical_ttc_s')-gt_query
    usable=unique & (result.column('optical_ttc_valid')>0) & np.isfinite(errors)
    metrics['optical_ttc_valid_fraction']=float(np.mean(result.column('optical_ttc_valid')))
    metrics['optical_ttc_error_samples']=int(np.count_nonzero(usable))
    metrics['optical_ttc_mae_s']=float(np.mean(abs(errors[usable]))) if np.any(usable) else None
    metrics['optical_ttc_rmse_s']=float(math.sqrt(np.mean(errors[usable]**2))) if np.any(usable) else None
    metrics['prediction_risk_fraction']=float(np.mean(result.column('scale_prediction_risk')))
    metrics['peak_visual_weight_gain']=float(max(result.column('visual_gain_u').max(),result.column('visual_gain_v').max()))
    if c['scale_aware']['box_fov_enabled']:
        metrics['peak_terminal_slack']=float(max(result.column('slack_u_N').max(),result.column('slack_v_N').max()))
    metrics['ttc_reference']='optical_depth_Z_over_negative_Zdot_at_scale_query_time'
    return metrics
