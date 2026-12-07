"""Native upstream parity, physical dynamics, switching and experiment checks."""
import csv
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from simulator.config import DEFAULT_CONFIG, effective_plant, load_config
from simulator.engine import iter_simulation, simulate
from simulator.geometry import R_C2B, rotation
from simulator.isb_nmpc import ISBNMPC, NATIVE, ROOT, VENDOR, WEIGHT_KEYS
from simulator.quadrotor import (BodyRateCommand, FRD_TO_FLU, GRAVITY, NED_TO_ENU,
    QuadrotorState, advance_quadrotor, bearing_quaternion, matrix_quaternion,
    quaternion_matrix, recovery_command)
from simulator.ros_source import parameter_audit
from simulator.targets import MODES


def physical_columns(result):
    return [n for n in result.columns if n not in ('cmd_x','cmd_y','cmd_z','raw_x','raw_y','raw_z',
        'cmd_elevation','cmd_azimuth','yaw_cmd','solver_kkt','solver_solve_ms')]


class Configuration(unittest.TestCase):
    def test_new_default_and_legacy_files_select_matching_models(self):
        c = load_config()
        self.assertEqual(c['controller']['method'], 'isb_nmpc')
        self.assertEqual(effective_plant(c), 'quadrotor')
        self.assertFalse(parameter_audit(c)['identical'])
        for filename in ('fov.yaml','ideal_plant.yaml'):
            old = load_config(DEFAULT_CONFIG.parent/filename)
            self.assertEqual(old['controller']['method'], 'png')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'old.yaml'
            p.write_text('target:\n  speed: 1.5\n')
            self.assertEqual(load_config(p)['controller']['method'], 'png')
            c = load_config(p, ['controller.method=isb_nmpc'])
            self.assertEqual(effective_plant(c), 'quadrotor')
        png = load_config(DEFAULT_CONFIG.parent/'png.yaml')
        self.assertEqual(effective_plant(png), 'first_order')
        self.assertTrue(parameter_audit(png)['identical'])

    def test_invalid_native_parameters_are_rejected(self):
        for override in ('isb_nmpc.control_period=0.013', 'isb_nmpc.nominal_target_range=0',
                'isb_nmpc.image_bound_margin=1', 'isb_nmpc.max_invalid_retries=1.5',
                'isb_nmpc.min_intercept_speed=4', 'isb_nmpc.R_yaw=0',
                'controller.method=unknown', 'plant.model=first_order'):
            with self.subTest(override=override), self.assertRaises(ValueError):
                load_config(overrides=[override])

    def test_vendored_source_matches_pinned_manifest(self):
        root = ROOT/'third_party/isb_nmpc'
        manifest = json.loads((root/'UPSTREAM.json').read_text())
        for relative, checksum in manifest['sha256'].items():
            self.assertEqual(hashlib.sha256((root/relative).read_bytes()).hexdigest(), checksum, relative)

    def test_png_does_not_load_native_library(self):
        with patch('simulator.isb_nmpc.native_library', side_effect=AssertionError('unneeded native load')):
            r = simulate(load_config(overrides=['controller.method=png','simulation.duration=0.1']))
        self.assertEqual(r.summary['controller_method'], 'png')


class QuadrotorDynamics(unittest.TestCase):
    def state(self, yaw=0.):
        return QuadrotorState(np.array([0.,0.,-6.]), np.zeros(3), yaw)

    def test_coordinates_quaternions_and_camera_roundtrip(self):
        for angles in ((0,0,0),(.3,-.4,2.),(-1.,.5,-2.8)):
            r = rotation(*angles)
            q = matrix_quaternion(NED_TO_ENU @ r @ FRD_TO_FLU)
            assert_allclose(NED_TO_ENU.T @ quaternion_matrix(q) @ FRD_TO_FLU, r, atol=5e-16)
            ray = np.array([.1,-.05,1.]); ray /= np.linalg.norm(ray)
            focus = bearing_quaternion(ray)
            assert_allclose(quaternion_matrix(focus)[:,2], ray, atol=5e-16)
            camera = matrix_quaternion(FRD_TO_FLU @ R_C2B)
            actual = quaternion_matrix(q) @ quaternion_matrix(camera) @ ray
            assert_allclose(actual, NED_TO_ENU @ r @ R_C2B @ ray, atol=5e-16)

    def test_hover_freefall_and_thrust_have_correct_signs(self):
        for thrust in (0., GRAVITY, GRAVITY+2.):
            s = self.state()
            for _ in range(100):
                advance_quadrotor(s, BodyRateCommand(thrust,np.zeros(3)), .01)
            expected = GRAVITY-thrust
            assert_allclose(s.velocity, [0,0,expected], atol=2e-13)
            assert_allclose(s.position, [0,0,-6+.5*expected], atol=2e-13)
            self.assertAlmostEqual(np.linalg.norm(s.quaternion),1.,places=14)

    def test_ned_yaw_rate_and_pitch_acceleration_sign(self):
        s = self.state()
        for _ in range(100):
            advance_quadrotor(s, BodyRateCommand(GRAVITY,np.array([0.,0.,.3])),.01)
        self.assertAlmostEqual(s.yaw,.3,places=11)
        self.assertAlmostEqual(s.yaw_rate,.3,places=11)
        s = self.state()
        advance_quadrotor(s, BodyRateCommand(GRAVITY,np.array([0.,-.5,0.])),.1)
        self.assertLess(s.pitch,0.)
        self.assertGreater(s.velocity[0],0.)

    def test_recovery_brakes_using_own_state_only(self):
        c = load_config()
        s = self.state(); s.velocity[:] = [2.,0.,0.]
        for _ in range(600):
            u = recovery_command(s,np.zeros(3),0.,c['plant'],c['isb_nmpc'])
            advance_quadrotor(s,u,.005)
        self.assertLess(np.linalg.norm(s.velocity),.01)
        self.assertEqual(list(inspect.signature(ISBNMPC.solve).parameters), ['self','state','camera_ray'])

    def test_rk4_converges_with_rotating_thrust(self):
        values=[]
        for dt in (.04,.02,.01):
            s=self.state()
            u=BodyRateCommand(GRAVITY,np.array([.15,-.35,.2]))
            for _ in range(round(1/dt)):
                advance_quadrotor(s,u,dt)
            values.append(np.r_[s.position,s.velocity,s.quaternion])
        coarse=np.linalg.norm(values[0]-values[2]); fine=np.linalg.norm(values[1]-values[2])
        self.assertLess(fine,coarse/10)


class NativeController(unittest.TestCase):
    def state(self):
        return QuadrotorState(np.array([0.,0.,-6.]), np.zeros(3), 0.)

    def test_configured_speed_rate_matches_elapsed_execution_time(self):
        c=load_config(overrides=['isb_nmpc.intercept_speed=10','isb_nmpc.min_intercept_speed=2'])
        solver=ISBNMPC(c); self.addCleanup(solver.close)
        s=self.state()
        period=c['isb_nmpc']['control_period']
        self.assertEqual(period,.05)
        previous=0.
        for _ in range(8):
            solver.solve(s,np.array([0.,0.,1.]))
            self.assertEqual(solver.status,0)
            current=float(solver.prediction[1,15])
            # The upstream single-precision QP may exceed its bound by a few
            # 1e-5 on a cold start; detect the former 2.5x clock error instead.
            self.assertLessEqual(abs(current-previous)/period,c['isb_nmpc']['max_delta_intercept_speed']+1e-4)
            previous=current

    def test_state_setup_limits_reset_and_independent_contexts(self):
        c=load_config()
        ray=np.array([.06,-.025,1.])
        a,b=ISBNMPC(c),ISBNMPC(c)
        self.addCleanup(a.close); self.addCleanup(b.close)
        s=self.state()
        first=a.solve(s,ray)
        first_prediction=a.prediction.copy()
        b.solve(s,np.array([-.1,.03,1.]))
        a.reset()
        again=a.solve(s,ray)
        assert_array_equal(a.prediction,first_prediction)
        assert_array_equal(again.rates_frd,first.rates_frd)
        self.assertEqual(again.thrust,first.thrust)
        assert_allclose(a.initial_state[:3],0)
        assert_allclose(a.initial_state[7:10],NED_TO_ENU @ s.velocity)
        self.assertEqual(a.initial_state[14],16.)
        assert_allclose(a.initial_state[16:18],0.)
        self.assertGreaterEqual(first.thrust,0.)
        self.assertLessEqual(first.thrust,50.)
        self.assertTrue(np.all(np.abs(first.rates_frd)<=np.array([1.1,1.4,.5])+1e-6))

    def test_direct_official_solver_and_original_output_function_match(self):
        # Compile the literal upstream updateControlCommand() function, rather
        # than a second hand-written formula standing in for the reference.
        original=(VENDOR/'src/so3_mpc_controller.cpp').read_text()
        start=original.index('template <typename T>\nquadrotor_common::ControlCommand So3MpcController<T>::updateControlCommand(')
        brace=original.index('{',start); end=brace+1; depth=1
        while depth:
            depth+=(original[end]=='{')-(original[end]=='}'); end+=1
        function=original[start:end]
        prefix=r'''
#include "isb_nmpc/so3_mpc_wrapper.h"
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cmath>
namespace ros { struct Time {}; }
namespace quadrotor_common {
enum class ControlMode { BODY_RATES };
struct ControlCommand { ros::Time timestamp,expected_execution_time; bool armed;
 ControlMode control_mode; float collective_thrust; Eigen::Vector3f bodyrates; Eigen::Quaternionf orientation; };
}
namespace isb_nmpc {
enum {kOriW=3,kOriX=4,kOriY=5,kOriZ=6};
template<typename T> class So3MpcController {
public:
 struct Params {T min_thrust_,max_thrust_,max_bodyrate_x_,max_bodyrate_y_,max_bodyrate_z_,max_roll_angle_rad_;} params_;
 Eigen::Matrix<T,kStateSize,1> est_state_;
 quadrotor_common::ControlCommand updateControlCommand(
  const Eigen::Ref<const Eigen::Matrix<T,kStateSize,1>> state,
  const Eigen::Ref<const Eigen::Matrix<T,kInputSize,1>> input,const ros::Time& time);
};
'''
        main=r'''
}
int main() {
 using namespace isb_nmpc;
 float weights[16],cfg[18],cam[4],own[7],focus[4];
 for(float& v:weights) std::cin>>v; for(float& v:cfg) std::cin>>v;
 for(float& v:cam) std::cin>>v; for(float& v:own) std::cin>>v; for(float& v:focus) std::cin>>v;
 So3MpcWrapper<float> w;
 Eigen::Matrix<float,9,9> Q=Eigen::Map<Eigen::Matrix<float,9,1>>(weights).asDiagonal();
 Eigen::Matrix<float,7,7> R=Eigen::Map<Eigen::Matrix<float,7,1>>(weights+9).asDiagonal();
 w.setCosts(Q,R,cfg[15]); w.setLimits(cfg[0],cfg[1],cfg[2],cfg[3],cfg[4]);
 const float rad=3.14159265358979323846f/180.f;
 w.setMaxRollAngle(std::min(89.f,cfg[5]+10.f)*rad);
 w.setInterceptSpeedLimits(cfg[6],cfg[7],cfg[8],cfg[9],cfg[10]);
 w.setImagePlaneParameters(0,0,cfg[16],cfg[17]);
 Eigen::Quaternionf qc(cam[0],cam[1],cam[2],cam[3]); qc.normalize(); w.setCameraParameters(qc);
 w.setTargetVelocity(Eigen::Vector3f::Zero()); w.setTimeScale(1.f);
 Eigen::Quaternionf q(own[0],own[1],own[2],own[3]); q.normalize(); if(q.w()<0) q.coeffs()*=-1;
 Eigen::Quaternionf f(focus[0],focus[1],focus[2],focus[3]); f.normalize(); if(f.w()<0) f.coeffs()*=-1;
 Eigen::Matrix<float,kStateSize,1> x=Eigen::Matrix<float,kStateSize,1>::Zero();
 x.segment<4>(3)<<q.w(),q.x(),q.y(),q.z(); x.segment<3>(7)=Eigen::Map<Eigen::Vector3f>(own+4);
 x.segment<4>(10)<<f.w(),f.x(),f.y(),f.z(); x(14)=std::max(cfg[11],cfg[12]);
 Eigen::Vector3f los=(q*(qc*(f*Eigen::Vector3f::UnitZ()))).normalized();
 w.setTerminalLine(Eigen::Vector3f::Zero(),los); w.setInterceptSpeedReference(f);
 const bool ok=w.solve(x);
 Eigen::Matrix<float,kStateSize,kSamples+1> states; Eigen::Matrix<float,kInputSize,kSamples> inputs;
 w.getStates(states); w.getInputs(inputs);
 So3MpcController<float> original;
 original.params_={cfg[0],cfg[1],cfg[2],cfg[3],cfg[4],cfg[5]*rad}; original.est_state_=x;
 auto command=original.updateControlCommand(states.col(1),inputs.col(0),ros::Time());
 std::cout<<std::setprecision(10)<<ok<<' '<<command.collective_thrust<<' '<<command.bodyrates.transpose();
 for(int i=0;i<states.size();++i) std::cout<<' '<<states.data()[i];
 for(int i=0;i<inputs.size();++i) std::cout<<' '<<inputs.data()[i];
 std::cout<<'\n';
}
'''
        c=load_config(); native=ISBNMPC(c); self.addCleanup(native.close)
        # Link against the unmodified wrapper already compiled into the library.
        library=Path(native.lib._name)
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'reference.cpp'; binary=Path(tmp)/'reference'
            source.write_text(prefix+function+main)
            subprocess.run(['g++','-std=c++17','-O2','-I/usr/include/eigen3',f'-I{NATIVE}',
                f'-I{VENDOR/"include"}',f'-I{VENDOR/"model/so3_quadrotor_mpc_codegen"}',
                str(source),str(library),f'-Wl,-rpath,{library.parent}','-o',str(binary)],check=True,capture_output=True,text=True)
            for angles,ray in (((0.,0.,0.),[.06,-.025,1.]), ((.7,.15,1.),[-.1,.04,1.])):
                s=self.state(); s.quaternion=matrix_quaternion(NED_TO_ENU @ rotation(*angles) @ FRD_TO_FLU); s.sync_attitude()
                native.reset(); cmd=native.solve(s,np.array(ray))
                own=np.r_[s.quaternion,NED_TO_ENU @ s.velocity].astype(np.float32)
                values=np.r_[[c['isb_nmpc'][k] for k in WEIGHT_KEYS],native.settings,native.camera_quaternion,own,bearing_quaternion(ray).astype(np.float32)]
                result=subprocess.run([str(binary)],input=' '.join(str(float(v)) for v in values),capture_output=True,text=True,check=True,env={'OMP_NUM_THREADS':'1'})
                expected=np.fromstring(result.stdout,sep=' ')
                self.assertEqual(expected[0],1.)
                assert_allclose(np.r_[cmd.thrust,FRD_TO_FLU @ cmd.rates_frd],expected[1:5],atol=2e-5,rtol=2e-5)
                assert_allclose(native.prediction.ravel(),expected[5:203],atol=2e-5,rtol=2e-5)
                assert_allclose(native.inputs.ravel(),expected[203:],atol=2e-5,rtol=2e-5)

    def test_warm_failure_reuses_command_before_zero_control_recovery(self):
        solver=ISBNMPC(load_config()); self.addCleanup(solver.close)
        s=self.state(); previous=solver.solve(s,np.array([0.,0.,1.]))
        statuses=[]
        for _ in range(16):
            cmd=solver.solve(s,np.array([0.,0.,-1.]))
            statuses.append(solver.status)
            if solver.status==1:
                assert_array_equal(cmd.rates_frd,previous.rates_frd)
                self.assertEqual(cmd.thrust,previous.thrust)
            if solver.status==2:
                assert_array_equal(cmd.rates_frd,0.)
                self.assertAlmostEqual(cmd.thrust,GRAVITY,places=5)
            previous=cmd
            if solver.status==3:
                break
        self.assertIn(1,statuses); self.assertIn(2,statuses); self.assertEqual(statuses[-1],3)
        solver.reset()
        solver.solve(s, np.array([0.,0.,1.]))
        self.assertEqual(solver.status, 0)


class SimulationIntegration(unittest.TestCase):
    def test_high_speed_figure_eight_reacquires_and_intercepts(self):
        c=load_config(DEFAULT_CONFIG.parent/'isb_nmpc_figure_eight.yaml')
        self.assertEqual(c['isb_nmpc']['intercept_speed'],10.)
        self.assertEqual(c['isb_nmpc']['min_intercept_speed'],2.)
        self.assertEqual(c['isb_nmpc']['nominal_target_range'],16.)
        self.assertEqual(c['simulation']['hit_radius'],.8)
        r=simulate(c)
        self.assertTrue(r.summary['hit'])
        self.assertLess(r.summary['hit_time_s'],20.)
        self.assertIsNone(r.summary['failure_reason'])
        phases=r.column('phase')
        search=np.flatnonzero(phases==4)
        self.assertGreater(len(search),0)
        self.assertTrue(np.any(phases[search[-1]+1:]==1))
        self.assertEqual(phases[-1],5)
        self.assertAlmostEqual(r.summary['final_distance_m'],.8,places=5)

    def test_all_motions_finish_without_nonfinite_physical_logs(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                r=simulate(load_config(overrides=[f'target.mode={mode}','simulation.duration=1.0']))
                for name in physical_columns(r):
                    self.assertTrue(np.all(np.isfinite(r.column(name))),name)
                self.assertIsNone(r.summary['failure_reason'])

    def test_default_hover_and_transverse_target_are_intercepted(self):
        for mode in ('hover','constant_velocity'):
            r=simulate(load_config(overrides=[f'target.mode={mode}','simulation.duration=15.0']))
            self.assertTrue(r.summary['hit'])
            self.assertAlmostEqual(r.summary['final_distance_m'],.8,places=6)

    def test_incremental_interleaving_and_repeatability(self):
        c=load_config(overrides=['target.mode=random_walk','simulation.duration=1.0'])
        expected=simulate(c)
        a,b=iter_simulation(c),iter_simulation(c)
        rows=[]
        while True:
            try:
                _,row=next(a); rows.append(row); next(b)
            except StopIteration:
                break
        b.close()
        indices=[i for i,n in enumerate(expected.columns) if n!='solver_solve_ms']
        assert_array_equal(np.asarray(rows)[:,indices],expected.data[:,indices])

    def test_native_failure_is_recorded_without_switching(self):
        c=load_config(overrides=['observer.mode=ideal','target.mode=hover',
            'target.position=[-20,0,-6]','simulation.duration=1.0'])
        r=simulate(c)
        self.assertEqual(r.summary['controller_method'],'isb_nmpc')
        self.assertIn('recovery exhausted',r.summary['failure_reason'])
        self.assertEqual(r.column('phase')[-1],6)
        self.assertEqual(r.column('solver_status')[-1],3)
        self.assertLess(r.summary['duration_s'],1.)

    def test_stream_loss_and_invalid_message_phase_thresholds(self):
        r=simulate(load_config(overrides=['observer.stream_stop_at=0.2','simulation.duration=2.0']))
        self.assertIn(4,r.column('phase'))
        c=load_config(overrides=['target.speed=10','isb_nmpc.max_bodyrate_z=0.01','simulation.duration=4.0'])
        r=simulate(c)
        lost=r.column('lost_frames'); phases=r.column('phase')
        self.assertTrue(np.all(lost[phases==2]<30))
        self.assertTrue(np.all(lost[phases==3]>=30))
        self.assertTrue(np.all(lost[phases==4]>=90))

    def test_saved_snapshot_export_plots_and_replay(self):
        from simulator.plotting import plot_result
        from simulator.replay import save_replay
        c=load_config(overrides=['simulation.duration=0.2'])
        r=simulate(c)
        with tempfile.TemporaryDirectory() as tmp:
            r.save(tmp); plot_result(r,tmp); save_replay(r,tmp)
            snapshot=load_config(Path(tmp)/'config.yaml')
            self.assertEqual(snapshot['controller']['method'],'isb_nmpc')
            self.assertEqual(snapshot['plant']['model'],'quadrotor')
            rr=simulate(snapshot)
            for name in physical_columns(r):
                assert_array_equal(r.column(name),rr.column(name))
            with (Path(tmp)/'trace.csv').open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(rows[0]['cmd_x'],'')
            summary=json.loads((Path(tmp)/'summary.json').read_text())
            self.assertIsNone(summary['velocity_tracking_rms_mps'])
            self.assertIn('isb_nmpc',(Path(tmp)/'replay.html').read_text())
            self.assertGreater((Path(tmp)/'diagnostics.png').stat().st_size,1000)

    def test_gui_switching_uses_the_same_engine_and_clears_state(self):
        from simulator.live import LiveWindow
        try:
            root=tk.Tk(); root.withdraw()
        except tk.TclError:
            self.skipTest('No display available')
        with tempfile.TemporaryDirectory() as tmp:
            window=LiveWindow(load_config(overrides=['simulation.duration=0.2']),tmp,root=root)
            try:
                errors=[]
                root.report_callback_exception=lambda *args: errors.append(args)
                root.update()
                self.assertEqual(errors,[])
                expected=simulate(window.config)
                window.advance_to(1.)
                for name in physical_columns(expected):
                    assert_array_equal(window.result.column(name),expected.column(name))
                window.method.set('png'); window.restart()
                self.assertEqual(window.config['controller']['method'],'png')
                self.assertEqual(str(window.entry_widgets['isb_nmpc.intercept_speed'].cget('state')),'disabled')
                window.advance_to(1.)
                self.assertEqual(window.result.summary['plant_model'],'first_order')
                window.method.set('isb_nmpc'); window.restart(); window.advance_to(1.)
                for name in physical_columns(expected):
                    assert_array_equal(window.result.column(name),expected.column(name))
            finally:
                window.close()


if __name__=='__main__':
    unittest.main()
