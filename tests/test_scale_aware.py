"""Pixel-only scale feedback, generated terminal constraints and regression cases."""
from copy import deepcopy
import ctypes
import hashlib
import json
import math
from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from simulator.config import DEFAULT_CONFIG, load_config
from simulator.engine import simulate
from simulator.isb_nmpc import ISBNMPC, ROOT, pointer
from simulator.quadrotor import QuadrotorState, BodyRateCommand, GRAVITY
from simulator.scale_sensor import BoxSensor, BoxMeasurement, project_box
from simulator.scale_estimation import LogScaleKF, ScaleGuidance
from simulator.scale_nmpc import ScaleAwareISBNMPC, ScaleNative


def config(*overrides):
    return load_config(DEFAULT_CONFIG.parent/'scale_aware.yaml',overrides)


def own_state():
    return QuadrotorState(np.array([0.,0.,-6.]),np.zeros(3),0.)


def usable_columns(result):
    return [i for i,name in enumerate(result.columns) if name not in ('solver_solve_ms','native_solve_ms')]


class ScaleSensorTests(unittest.TestCase):
    def test_projection_has_no_screen_size_floor_and_unknown_size_cancels(self):
        c=config();obs=deepcopy(c['observer']);obs['camera_offset_body']=[0,0,0]
        s=deepcopy(c['scale_sensor']);s['shape']='billboard';s['target_height']=.15
        a=project_box(np.zeros(3),np.array([20.,0.,0.]),(0,0,0),obs,s,0)
        b=project_box(np.zeros(3),np.array([40.,0.,0.]),(0,0,0),obs,s,0)
        widths=[g.rectangle[2]-g.rectangle[0] for g in (a,b)]
        self.assertAlmostEqual(widths[0]/widths[1],2.)
        self.assertAlmostEqual(widths[0],obs['focal_length']*s['target_width']/20)
        s['target_width']=.001
        tiny=project_box(np.zeros(3),np.array([40.,0.,0.]),(0,0,0),obs,s,0)
        self.assertLess(tiny.rectangle[2]-tiny.rectangle[0],1.)
        gamma_a=math.log(widths[0]/widths[1])
        s['target_width']=2.
        large=[project_box(np.zeros(3),np.array([z,0.,0.]),(0,0,0),obs,s,0) for z in (20.,40.)]
        gamma_b=math.log((large[0].rectangle[2]-large[0].rectangle[0])/(large[1].rectangle[2]-large[1].rectangle[0]))
        self.assertAlmostEqual(gamma_a,gamma_b)

    def test_truncation_is_clipped_measurement_but_evaluation_keeps_geometry(self):
        c=config();obs=deepcopy(c['observer']);obs['camera_offset_body']=[0,0,0]
        sensor=BoxSensor(obs,c['scale_sensor'],42)
        east = obs['image_width']/obs['focal_length']-.05
        m,g=sensor.sample(np.zeros(3),np.array([2.,east,0.]),(0,0,0),0.,0)
        self.assertTrue(m.valid);self.assertTrue(m.truncated);self.assertTrue(g.truncated)
        self.assertLessEqual(m.u+m.width/2,obs['image_width'])
        self.assertGreater(g.rectangle[2],obs['image_width'])
        self.assertFalse(hasattr(m,'camera_depth'))
        self.assertFalse(hasattr(m,'target_width'))

    def test_noise_quantization_dropouts_and_rotation_are_reproducible(self):
        c=config();s=deepcopy(c['scale_sensor']);s.update(noise_std_px=1.,pixel_quantization=1.,drop_probability=.3,target_yaw_rate=1.)
        a,b=BoxSensor(c['observer'],s,7),BoxSensor(c['observer'],s,7)
        samples=[]
        for i in range(40):
            args=(np.array([0,0,-6]),np.array([20.,0.,-5]),(0,0,0),i/30,i)
            ma,ga=a.sample(*args);mb,gb=b.sample(*args)
            self.assertEqual(ma,mb);self.assertEqual(ga,gb);samples.append(ma)
        self.assertTrue(any(not m.valid for m in samples))
        self.assertGreater(np.ptp([m.width for m in samples]),1.)

    def test_offscreen_frames_do_not_shift_shared_dropout_mask(self):
        c=config();s=deepcopy(c['scale_sensor']);s['drop_probability']=.4
        a,b=BoxSensor(c['observer'],s,5),BoxSensor(c['observer'],s,5)
        for i in range(20):
            # Only one method loses projection for this frame.
            a.sample(np.zeros(3),np.array([-20.,0,0]),(0,0,0),i/30,i)
            b.sample(np.zeros(3),np.array([20.,0,0]),(0,0,0),i/30,i)
        for i in range(20,50):
            args=(np.zeros(3),np.array([20.,0,0]),(0,0,0),i/30,i)
            self.assertEqual(a.sample(*args)[0],b.sample(*args)[0])


class ScaleFilterTests(unittest.TestCase):
    def filter(self):
        c=config();return LogScaleKF(c['scale_aware'],1920,1080)

    def populate(self,kf,gw=.2,gh=.2):
        for i in range(121):
            t=i/30
            kf.update(BoxMeasurement(t,i,960,540,40*math.exp(gw*t),20*math.exp(gh*t),.99,True,False))
        return kf.query(4.,np.array([0.,0.,1.]))

    def test_linear_log_scale_and_area_factor_two(self):
        kf=self.filter();e=self.populate(kf)
        self.assertTrue(e.valid)
        self.assertAlmostEqual(e.gamma,.2,places=4)
        self.assertAlmostEqual(e.ttc,5.,places=3)
        self.assertAlmostEqual(e.sigma,math.sqrt(e.width*e.height/(1920*1080)))
        self.assertGreaterEqual(np.linalg.eigvalsh(e.covariance).min(),-1e-12)

    def test_duplicate_stamp_prediction_and_truncation_do_not_add_measurements(self):
        kf=self.filter();self.populate(kf);count=kf.updates;p=kf.p.copy();x=kf.x.copy()
        self.assertFalse(kf.update(BoxMeasurement(4.,120,960,540,999,999,.99,True,False)))
        self.assertEqual(kf.updates,count)
        kf.query(4.02,np.array([0,0,1.]));assert_array_equal(kf.x,x);assert_array_equal(kf.p,p)
        self.assertFalse(kf.update(BoxMeasurement(4.04,121,960,540,999,999,.99,True,True)))
        self.assertEqual(kf.updates,count)
        self.assertEqual(kf.query(4.04,np.array([0,0,1.])).reason,'truncated')

    def test_stationary_receding_shape_change_rotation_and_staleness_are_gated(self):
        for gw,gh in ((0.,0.),(-.2,-.2),(.8,-.8)):
            e=self.populate(self.filter(),gw,gh)
            self.assertFalse(e.valid);self.assertIsNone(e.ttc)
        kf=self.filter();self.populate(kf)
        self.assertEqual(kf.query(4,np.array([0,0,1.]),2.).reason,'camera_rotation')
        self.assertEqual(kf.query(4,np.array([1.,0.,1.])).reason,'off_axis')
        self.assertEqual(kf.query(5,np.array([0,0,1.])).reason,'stale')

    def test_invalid_observations_and_jump_do_not_poison_filter(self):
        kf=self.filter();self.populate(kf)
        count=kf.updates
        self.assertFalse(kf.update(BoxMeasurement(4.04,121,960,540,1e8,1e8,.99,True,False)))
        self.assertEqual(kf.last_reason,'innovation');self.assertEqual(kf.updates,count)
        self.assertFalse(kf.update(BoxMeasurement(float('nan'),122,0,0,40,20,.9,True,False)))
        self.assertFalse(kf.update(BoxMeasurement(4.08,123,0,0,float('nan'),20,.9,True,False)))
        self.assertTrue(np.all(np.isfinite(kf.x)))

    def test_covariance_inflation_weight_cap_and_uncertain_braking_hold(self):
        c=config();kf=self.filter();e=self.populate(kf,1.,1.)
        g=ScaleGuidance(c['scale_aware'],c['observer'],c['isb_nmpc'])
        s=g.update(e,3.,4.)
        self.assertLess(s.ttc_factor,1.)
        factor=s.ttc_factor
        bad=deepcopy(e);bad.valid=False;bad.reason='truncated';bad.confidence=0.
        second=g.update(bad,3.,4.05)
        self.assertEqual(second.ttc_factor,factor)
        giant=deepcopy(e);giant.state[:2]=np.log([2.,2.])
        s=g.update(giant,3.,4.1)
        self.assertTrue(s.prediction_risk);self.assertTrue(s.impossible_nodes.any())
        self.assertTrue(np.all(s.cost_radii>0))
        self.assertLessEqual(s.weight_gains.max(),4.)
        self.assertGreaterEqual(s.half_extents[-1,0],s.half_extents[0,0])

    def test_dynamic_cost_switch_is_independent_of_box_constraint(self):
        c=config();c['scale_aware'].update(box_fov_enabled=False,ttc_enabled=False)
        e=self.populate(self.filter())
        s=ScaleGuidance(c['scale_aware'],c['observer'],c['isb_nmpc']).update(e,3.,4.)
        self.assertGreater(s.weight_gains.max(),1.)
        self.assertEqual(s.desired_speed,3.)
        self.assertFalse(s.impossible_nodes.any())

    def test_pure_camera_and_target_rotation_in_projected_observations(self):
        c=config();obs=deepcopy(c['observer']);obs['camera_offset_body']=[0,0,0]
        for camera_moves in (True,False):
            sensor=deepcopy(c['scale_sensor']);sensor['target_depth']=.1;sensor['target_width']=1.
            sensor['target_yaw_rate']=0. if camera_moves else 1.
            source=BoxSensor(obs,sensor,1);kf=self.filter()
            for i in range(61):
                t=i/30;attitude=(0,0,.1*math.sin(20*t)) if camera_moves else (0,0,0)
                m,_=source.sample(np.zeros(3),np.array([20.,0.,0]),attitude,t,i)
                kf.update(m)
            estimate=kf.query(2.,np.array([0.,0.,1.]),abs(2*math.cos(40)) if camera_moves else 0.)
            self.assertFalse(estimate.valid)


class ScaleNativeTests(unittest.TestCase):
    def schedule(self):
        c=config();kf=LogScaleKF(c['scale_aware'],1920,1080)
        kf.update(BoxMeasurement(0,0,960,540,40,20,.99,True,False))
        g=ScaleGuidance(c['scale_aware'],c['observer'],c['isb_nmpc'])
        return c,g.update(kf.query(0,np.array([0,0,1.])),3.,0.)

    def test_terminal_box_constraint_really_uses_terminal_slack(self):
        c,s=self.schedule();native=ScaleNative(c['isb_nmpc'],c['observer']);self.addCleanup(native.close)
        # Only terminal box is too tall to fit; symmetric edges require slack.
        required=.06
        s.half_extents[:]=0;s.half_extents[-1,1]=native.base[1]+required
        native.solve(own_state(),np.array([0,0,1.]),s,True)
        self.assertEqual(native.status,0)
        self.assertGreaterEqual(native.prediction[-1,17],required-1e-4)
        self.assertGreater(native.inputs[-1,6],0.)
        self.assertEqual(native.initial_state[17],0.)
        native.reset();native.solve(own_state(),np.array([0,0,1.]),s,False)
        self.assertEqual(native.status,0)
        assert_allclose(native.inputs[-1,5:7],0,atol=1e-5)

    def test_initial_slack_is_rebuilt_and_generated_terminal_function_is_gated(self):
        c,s=self.schedule();native=ScaleNative(c['isb_nmpc'],c['observer']);self.addCleanup(native.close)
        required=.06
        s.half_extents[:]=[.1,native.base[1]+required]
        native.solve(own_state(),np.array([0,0,1.]),s,True)
        self.assertAlmostEqual(native.initial_state[17],required,places=6)
        s.half_extents[:]=0
        native.solve(own_state(),np.array([0,0,1.]),s,True)
        self.assertEqual(native.initial_state[17],0.)
        # Inspect the generated terminal symbolic function independently of QP status.
        lib=native.lib
        f=lib.scale_evaluate_terminal;f.argtypes=[ctypes.POINTER(ctypes.c_float)]*2
        x=native.initial_state.copy();x[16:]=0
        od=np.zeros(29,dtype=np.float32);od[23:25]=native.base;od[26:28]=[.2,-.1];od[28]=1;od[25]=1
        incoming=np.r_[x,od].astype(np.float32);out=np.zeros(1024,dtype=np.float32)
        f(pointer(incoming),pointer(out))
        self.assertGreater(np.max(out[:4]),0.)
        incoming[-1]=0;f(pointer(incoming),pointer(out));assert_allclose(out[:4],0.,atol=0)

    def test_contexts_reset_and_both_libraries_do_not_share_globals(self):
        c,s=self.schedule();a=ScaleNative(c['isb_nmpc'],c['observer']);b=ScaleNative(c['isb_nmpc'],c['observer']);old=ISBNMPC(c)
        for native in (a,b,old):self.addCleanup(native.close)
        state=own_state();a.solve(state,np.array([0,0,1.]),s,True);expected=a.prediction.copy()
        b.solve(state,np.array([.1,0,1.]),s,True);old.solve(state,np.array([-.2,.1,1.]))
        a.reset()
        assert_array_equal(a.prediction,0.);assert_array_equal(a.inputs,0.)
        a.solve(state,np.array([0,0,1.]),s,True)
        # qpOASES can leave near-zero roundoff in a perfectly symmetric QP.
        assert_allclose(a.prediction,expected,rtol=0,atol=1e-12)

    def test_too_large_initial_slack_records_recovery_exhaustion(self):
        c,s=self.schedule();native=ScaleNative(c['isb_nmpc'],c['observer']);self.addCleanup(native.close)
        s.half_extents[:]=2000
        for _ in range(6):native.solve(own_state(),np.array([0,0,1.]),s,True)
        self.assertEqual(native.status,3)
        self.assertEqual(native.diagnostics[0],-101)

    def test_generated_files_and_dynamics_proof_match(self):
        path=ROOT/'simulator/native/scale_aware_codegen'
        manifest=json.loads((path/'generation.json').read_text())
        self.assertEqual(manifest['terminal_residuals'],5)
        self.assertEqual(manifest['online_data'],29)
        for name,checksum in manifest['sha256'].items():
            self.assertEqual(hashlib.sha256((path/name).read_bytes()).hexdigest(),checksum,name)
        proofs=json.loads((path/'dynamics_verification.json').read_text())
        self.assertTrue(all(x['samples']==100 and x['maximum_rhs_error']==0 for x in proofs))


class ScaleIntegrationTests(unittest.TestCase):
    def test_controller_truth_boundary_and_engine_solver_exhaustion(self):
        controller=ScaleAwareISBNMPC(config());self.addCleanup(controller.close)
        self.assertFalse(hasattr(controller,'config'))
        self.assertNotIn('target_width',controller.c)
        def exhausted(native,*args):
            native.status=3;native.diagnostics[0]=-101
            return BodyRateCommand(GRAVITY,np.zeros(3))
        with patch.object(ScaleNative,'solve',exhausted):
            r=simulate(config('simulation.duration=0.1'))
        self.assertEqual(r.summary['controller_method'],'scale_aware_isb_nmpc')
        self.assertIn('recovery exhausted',r.summary['failure_reason'])
        self.assertEqual(r.column('phase')[-1],6)
        self.assertEqual(r.column('solver_feedback_status')[-1],-101)

    def test_old_trace_and_all_features_disabled_match_exactly(self):
        original=simulate(load_config(overrides=['simulation.duration=1.0']))
        c=config('simulation.duration=1.0','scale_aware.ttc_enabled=false','scale_aware.box_fov_enabled=false',
                 'scale_aware.dynamic_cost_enabled=false','scale_sensor.drop_probability=1')
        with patch('simulator.scale_nmpc.scale_library',side_effect=AssertionError('unused new solver')):
            r=simulate(c)
        for name in original.columns:
            if name!='solver_solve_ms':assert_array_equal(r.column(name),original.column(name),err_msg=name)
        self.assertEqual(r.summary['solver_backend'],'original_isb')

    def test_nine_motions_and_seeded_repeatability(self):
        from simulator.targets import MODES
        for mode in MODES:
            with self.subTest(mode=mode):
                r=simulate(config(f'target.mode={mode}','simulation.duration=1.0'))
                self.assertIsNone(r.summary['failure_reason'])
                for name in ('self_x','self_y','self_z','vx','vy','vz','thrust_mps2','visual_gain_u','visual_gain_v'):
                    self.assertTrue(np.all(np.isfinite(r.column(name))))
        c=config('target.mode=random_walk','simulation.duration=1.0','scale_sensor.noise_std_px=1','scale_sensor.drop_probability=0.1')
        a,b=simulate(c),simulate(c)
        assert_array_equal(a.data[:,usable_columns(a)],b.data[:,usable_columns(b)])

    def test_frames_stop_at_detection_stream_and_duplicates_do_not_update(self):
        r=simulate(config('simulation.duration=1.0','observer.stream_stop_at=0.2'))
        self.assertLessEqual(r.column('bbox_timestamp_s').max(),.2)
        self.assertLessEqual(r.column('scale_update_count').max(),7)
        self.assertIn(4,r.column('phase'))
        r=simulate(config('simulation.duration=1.0'))
        self.assertEqual(r.column('scale_update_count')[-1],31)

    def test_closed_loop_hover_and_high_speed_figure_eight(self):
        for mode,speed,minimum in [('hover',3.,.8),('figure_eight',10.,2.)]:
            r=simulate(config(f'target.mode={mode}',f'isb_nmpc.intercept_speed={speed}',
                              f'isb_nmpc.min_intercept_speed={minimum}'))
            self.assertIsNone(r.summary['failure_reason'])
            self.assertTrue(np.all(np.isfinite(r.vector('self_'))))
            if mode=='hover':self.assertTrue(r.summary['hit'])
            self.assertLessEqual(r.summary['peak_visual_weight_gain'],4.)
            self.assertGreater(r.summary['optical_ttc_valid_fraction'],0.)

    def test_export_and_saved_snapshot(self):
        from simulator.plotting import plot_result
        from simulator.replay import save_replay
        r=simulate(config('simulation.duration=0.2'))
        with tempfile.TemporaryDirectory() as tmp:
            r.save(tmp);plot_result(r,tmp);save_replay(r,tmp)
            self.assertTrue((Path(tmp)/'scale_horizon.csv').exists())
            self.assertGreater((Path(tmp)/'diagnostics.png').stat().st_size,1000)
            self.assertGreater((Path(tmp)/'scale_diagnostics.png').stat().st_size,1000)
            data=json.loads((Path(tmp)/'summary.json').read_text())
            self.assertEqual(data['ttc_reference'],'optical_depth_Z_over_negative_Zdot_at_scale_query_time')
            c=load_config(Path(tmp)/'config.yaml');rerun=simulate(c)
            assert_array_equal(r.data[:,usable_columns(r)],rerun.data[:,usable_columns(rerun)])

    def test_paired_baseline_and_all_off_share_dropouts_exactly(self):
        from simulator.scale_comparison import variants, compare
        base=config('simulation.duration=1.0','scale_sensor.drop_probability=0.35')
        settings=list(variants(base,['original_isb','all_off']))
        a,b=(simulate(c) for _,c in settings)
        for name in a.columns:
            if name!='solver_solve_ms':assert_array_equal(a.column(name),b.column(name),err_msg=name)
        with tempfile.TemporaryDirectory() as tmp:
            rows=compare(config('simulation.duration=0.1'),tmp,['hover'],[1],['original_isb','full'],plots=False)
            self.assertEqual(len(rows),2)
            self.assertTrue((Path(tmp)/'aggregates.json').exists())
            self.assertEqual(rows[0]['seed'],rows[1]['seed'])

    def test_gui_switches_all_three_and_uses_real_pixel_box(self):
        from simulator.live import LiveWindow
        try:root=tk.Tk();root.withdraw()
        except tk.TclError:self.skipTest('No display')
        with tempfile.TemporaryDirectory() as tmp:
            window=LiveWindow(config('simulation.duration=0.2'),tmp,root=root)
            try:
                root.update();window.advance_to(1.)
                self.assertEqual(window.result.summary['controller_method'],'scale_aware_isb_nmpc')
                self.assertIn('视觉跟踪',window.metrics_text.get())
                window.images((640,360))
                for method in ('png','isb_nmpc','scale_aware_isb_nmpc'):
                    window.method.set(method);window.restart();window.advance_to(1.)
                    self.assertEqual(window.result.summary['controller_method'],method)
                window.scale_switches['ttc_enabled'].set(False);window.restart()
                self.assertFalse(window.config['scale_aware']['ttc_enabled'])
            finally:window.close()


if __name__=='__main__':unittest.main()
