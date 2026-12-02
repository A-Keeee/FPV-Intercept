"""File-based diagnostics, suitable for headless runs and parameter comparison."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#2563a6", "#b56a15"


def plot_result(result, directory):
    t = result.column("time_s")
    method = result.summary.get("controller_method", "png")
    isb = method in {"isb_nmpc", "scale_aware_isb_nmpc"}
    svpn = method == "svpn_ttc"
    quadrotor_mode = isb or svpn
    own, target = result.vector("self_"), result.vector("target_")
    fig = plt.figure(figsize=(15, 17), layout="constrained")
    ax = fig.add_subplot(4, 2, 1, projection="3d")
    ax.plot(own[:, 0], own[:, 1], -own[:, 2], color=BLUE, label="Self")
    ax.plot(target[:, 0], target[:, 1], -target[:, 2], color=ORANGE, label="Target")
    ax.scatter(*[own[0, 0], own[0, 1], -own[0, 2]], color=BLUE, marker="o")
    ax.scatter(*[target[0, 0], target[0, 1], -target[0, 2]], color=ORANGE, marker="o")
    ax.set(xlabel="North (m)", ylabel="East (m)", zlabel="Height (m)", title="3D trajectories")
    extents = np.ptp(np.vstack((own, target)), axis=0)
    ax.set_box_aspect(np.maximum(extents, max(float(extents.max())*.2, 1.)))
    ax.legend()
    ax = fig.add_subplot(4, 2, 2)
    ax.plot(own[:, 1], own[:, 0], color=BLUE, label="Self")
    ax.plot(target[:, 1], target[:, 0], color=ORANGE, label="Target")
    ax.scatter([own[0, 1], target[0, 1]], [own[0, 0], target[0, 0]], color=[BLUE, ORANGE])
    ax.set(xlabel="East (m)", ylabel="North (m)", title="Top view")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend()
    ax = fig.add_subplot(4, 2, 3)
    ax.plot(t, result.column("distance_m"), color=BLUE, label="Range")
    ax.axhline(result.config["simulation"]["hit_radius"], color=ORANGE, ls="--", label="Success radius")
    ax.set(ylabel="Distance (m)", title="Relative distance")
    ax.legend()
    ax = fig.add_subplot(4, 2, 4)
    ax.plot(t, np.linalg.norm(result.vector("v"), axis=1), color=BLUE, label="Actual")
    if isb:
        ax.plot(t, result.column("scheduled_closing_speed_mps"),
                color=ORANGE, ls="--",
                label="Desired closing speed")
    elif svpn:
        ax.plot(t, result.column("nominal_closing_speed_mps"),
                color=ORANGE, ls="--",
                label="SVPN nominal speed reference")
    else:
        ax.plot(t, np.linalg.norm(result.vector("cmd_"), axis=1),
                color=ORANGE, ls="--", label="Command")
    ax.plot(t, np.linalg.norm(result.vector("target_v"), axis=1), color="0.45", label="Target")
    ax.set(ylabel="Speed (m/s)", title="Speed response")
    ax.legend()
    ax = fig.add_subplot(4, 2, 5)
    ax.plot(t, np.linalg.norm(result.vector("a")[:, :2], axis=1), color=BLUE, label="Actual horizontal")
    ax.plot(t, result.column("az"), color=ORANGE, label="Actual vertical (Down +)")
    ax.set(ylabel="Acceleration (m/s²)", title="Physical acceleration")
    ax.legend()
    ax = fig.add_subplot(4, 2, 6)
    ax.plot(t, result.column("bearing_error_deg"), color=BLUE, label="Optical-axis angle")
    outside = result.column("in_fov") < .5
    ax.fill_between(t, 0, 1, where=outside, transform=ax.get_xaxis_transform(), color=ORANGE,
                    alpha=.15, label="Outside FOV")
    ax.set(ylabel="Angle (deg)", title="Target centering (exact observation)")
    ax.legend()
    ax = fig.add_subplot(4, 2, 7)
    bodyrate_columns = {
        f"bodyrate_{axis}_radps" for axis in "xyz"
    }
    bodyrate_mode = (
        isb or (svpn and bodyrate_columns.issubset(set(result.columns)))
    )

    if bodyrate_mode:
        for axis, color in zip("xyz", (BLUE, ORANGE, "0.45")):
            ax.plot(t, result.column(f"bodyrate_{axis}_radps"),
                    color=color, label=f"Body rate {axis} (FRD)")
        title = (
            "SVPN-TTC body-rate commands"
            if svpn else "ISB-NMPC body-rate commands"
        )
        ax.set(ylabel="Rate (rad/s)", title=title)
    else:
        for name, label, color, style in (
            ("los_elevation", "LOS elevation", BLUE, "-"),
            ("cmd_elevation", "Command elevation", BLUE, "--"),
            ("los_azimuth", "LOS azimuth", ORANGE, "-"),
            ("cmd_azimuth", "Command azimuth", ORANGE, "--")
        ):
            ax.plot(t, np.degrees(np.unwrap(result.column(name))),
                    label=label, color=color, ls=style)
        ax.set(ylabel="Angle (deg)",
               title="PNG LOS and command angles (unwrapped)")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(4, 2, 8)
    ax.plot(t, np.degrees(result.column("roll")), color=BLUE,
            label="Roll" if quadrotor_mode else "Approx. roll")
    ax.plot(t, np.degrees(result.column("pitch")), color=ORANGE,
            label="Pitch" if quadrotor_mode else "Approx. pitch")
    ax.set(ylabel="Angle (deg)",
           title="Quaternion-integrated attitude" if quadrotor_mode
           else "Reduced-order camera attitude")
    ax.legend()
    for ax in fig.axes[1:]:
        ax.grid(alpha=.2)
        if ax not in fig.axes[:2]:
            ax.set_xlabel("Time (s)")
    s = result.summary
    event = s.get("failure_reason") or (f"success at {s['hit_time_s']:.3f} s" if s["hit"] else "no success within horizon")
    display_method = {
        "png": "Visual PNG",
        "isb_nmpc": "ISB-NMPC",
        "scale_aware_isb_nmpc": "Scale-Aware ISB-NMPC",
        "svpn_ttc": "SVPN-TTC"
    }.get(method, method)
    fig.suptitle(f"{display_method} · {s['target_mode']} · {event}\n"
                 f"min range {s['minimum_distance_m']:.3f} m · FOV {s['fov_time_fraction']:.1%}", fontsize=15)
    fig.supxlabel(f"Source: numerical simulation · {s['observer_mode']} bearing · {s['plant_model']} plant · "
                  f"t = 0–{s['duration_s']:.3f} s · seed {s['seed']}", fontsize=9)
    path = Path(directory) / "diagnostics.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    if result.summary.get('controller_method') == 'scale_aware_isb_nmpc':
        plot_scale_result(result, directory)
    return path


def plot_scale_result(result, directory):
    """Image-scale and optimizer diagnostics; no target truth feeds back."""
    t = result.column('time_s')
    c = result.column
    fig, axes = plt.subplots(4, 2, figsize=(15, 13), layout='constrained')
    axes = axes.ravel()
    for name, label in [('bbox_width_px','Measured width'),('bbox_height_px','Measured height')]:
        axes[0].plot(t,c(name),label=label)
    axes[0].set(title='Raw pixel box (no display-size floor)',ylabel='Pixels')
    axes[1].plot(t,c('scale_gamma_w'),label='Log width rate')
    axes[1].plot(t,c('scale_gamma_h'),label='Log height rate')
    gamma=(c('scale_gamma_w')+c('scale_gamma_h'))/2
    axes[1].fill_between(t,gamma-2*c('scale_gamma_std'),gamma+2*c('scale_gamma_std'),alpha=.15,label='Mean rate +/- 2 sigma')
    axes[1].set(title='Four-state log-scale KF',ylabel='Expansion rate (1/s)')
    axes[2].plot(t,np.where(c('optical_ttc_valid')>0,c('optical_ttc_s'),np.nan),label='Valid optical TTC')
    for key in ('tau_slow','tau_fast'):
        axes[2].axhline(result.config['scale_aware'][key],ls='--',label=key)
    axes[2].set(title='Optical depth TTC; invalid values are empty',ylabel='Seconds')
    axes[3].plot(t,c('scale_confidence'),label='Scale confidence')
    axes[3].plot(t,c('ttc_factor'),label='Held / filtered TTC factor')
    axes[3].plot(t,c('bbox_truncated'),ls=':',label='Truncated box')
    axes[3].set(title='Trust and braking memory',ylim=(-.05,1.05))
    axes[4].plot(t,c('original_los_speed_mps'),label='Original LOS reference')
    axes[4].plot(t,c('scale_desired_speed_mps'),label='Scale-aware reference')
    axes[4].plot(t,np.linalg.norm(result.vector('v'),axis=1),alpha=.6,label='Actual total speed')
    axes[4].set(title='Desired closing speed is not a total-speed cap',ylabel='m/s')
    for key,label in [('box_half_u_0','Current horizontal'),('box_half_v_0','Current vertical'),
                      ('box_half_u_N','Horizon horizontal'),('box_half_v_N','Horizon vertical')]:
        axes[5].plot(t,c(key),label=label)
    axes[5].set(title='Inflated predicted half box',ylabel='Normalized camera plane')
    axes[6].plot(t,c('visual_gain_u'),label='Horizontal weight gain')
    axes[6].plot(t,c('visual_gain_v'),label='Vertical weight gain')
    axes[6].plot(t,c('scale_prediction_risk'),ls=':',label='Short-model risk')
    axes[6].set(title='Bounded dynamic centering cost',ylabel='Relative visual weight')
    axes[7].plot(t,c('slack_u_N'),label='Terminal horizontal slack')
    axes[7].plot(t,c('slack_v_N'),label='Terminal vertical slack')
    axes[7].set(title='Terminal soft-constraint violation',ylabel='Normalized camera plane')
    for ax in axes:
        ax.grid(alpha=.2);ax.legend(fontsize=8);ax.set_xlabel('Time (s)')
    s=result.summary
    fig.suptitle(f'Scale-Aware ISB-NMPC / {s["target_mode"]} / seed {s["seed"]}\n'
                 f'Full box {s["full_box_visible_fraction"]:.1%}; solver p95 {s.get("solver_p95_ms",0):.2f} ms')
    path=Path(directory)/'scale_diagnostics.png'
    fig.savefig(path,dpi=130);plt.close(fig)
    return path


def plot_comparison(rows, directory, title="Scenario comparison", parameter=None):
    fig, axes = plt.subplots(2, 1, figsize=(12, max(7, len(rows)*.22)), layout="constrained")
    labels = [f"{r.get('controller_method', 'png')} / {r['target_mode']} / seed {r['seed']}" +
              (f" / {parameter}={r['parameter_value']}" if parameter else "") for r in rows]
    x = np.arange(len(rows))
    axes[0].barh(x, [r["minimum_distance_m"] for r in rows], color=BLUE)
    axes[0].set(yticks=x, yticklabels=labels, xlabel="Minimum distance (m)", title="Closest approach")
    axes[0].invert_yaxis()
    times = [r["hit_time_s"] if r["hit"] else r["duration_s"] for r in rows]
    axes[1].barh(x, times, color=[BLUE if r["hit"] else "0.7" for r in rows])
    axes[1].set(yticks=x, yticklabels=labels, xlabel="Time (s)", title="Success time; gray = horizon without success")
    axes[1].invert_yaxis()
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
    fig.suptitle(title)
    fig.supxlabel("Source: numerical simulation; actual run settings saved beside each trace", fontsize=9)
    path = Path(directory) / "comparison.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
