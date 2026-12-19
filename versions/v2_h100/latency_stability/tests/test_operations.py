import asyncio
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS, ModuleType
import unittest
from unittest.mock import Mock, patch
import config
import manage
import launch
import deadline_local
from fakes import FakeClock
from modal._utils.async_utils import synchronizer as real_sdk_synchronizer

class OperationTests(unittest.TestCase):
    def call(self,module,args):
        with patch.object(sys,'argv',[module.__file__,*args]),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):return module.main()
    def test_all_profiles_retain_image_settings(self):
        for name in config.PROFILES:
            p=config.load_profile(name)
            self.assertEqual((p['gpu'],p['width'],p['height'],p['steps']),('H100',768,432,2))
            self.assertFalse(p['int8']);self.assertFalse(p['spatial_cache'])
    def test_unknown_profile_rejected(self):
        with self.assertRaises(ValueError):config.load_profile('b200')
    def test_modified_fixed_settings_rejected(self):
        p=config.load_profile();p['width']=384
        with patch.object(Path,'read_text',return_value=json.dumps(p)),self.assertRaises(ValueError):config.load_profile()
    def test_history_strength_limited(self):
        p=config.load_profile();p['temporal_strength']=.5
        with patch.object(Path,'read_text',return_value=json.dumps(p)),self.assertRaises(ValueError):config.load_profile()
    def test_plan_never_configures_cloud(self):
        with patch.object(manage,'configure',side_effect=AssertionError('Cloud must stay off')):self.call(manage,['plan'])
    def test_unapproved_start_never_configures_cloud(self):
        for value in ([],['--approved-usd','0'],['--approved-usd','21'],['--approved-usd','nan']):
            with self.subTest(value=value),patch.object(manage,'configure',side_effect=AssertionError('Cloud must stay off')),self.assertRaises(SystemExit):self.call(manage,['start',*value])
    def test_missing_state_never_configures_cloud(self):
        for action in ('status','stop'):
            with self.subTest(action=action),patch.object(manage,'configure',side_effect=AssertionError('Cloud must stay off')),self.assertRaises(SystemExit):self.call(manage,[action])
    def test_only_unique_v2_app_names_accepted(self):
        self.assertEqual(manage.validate_state({'app_name':'fynd-tryon-v2-latency-1234abcd'}),'fynd-tryon-v2-latency-1234abcd')
        for name in ('fynd-tryon','fynd-tryon-pt','fynd-tryon-v2-latency-1234abcd-watch','fynd-tryon-v2-latency-zzzzzzzz'):
            with self.subTest(name=name),self.assertRaises(ValueError):manage.validate_state({'app_name':name})
    def test_stop_rejects_b200_before_importing_sdk(self):
        with self.assertRaises(ValueError):manage.stop({'app_name':'fynd-tryon'},Path('unused'))
    def test_launch_defaults_to_plan(self):
        with patch.object(launch.subprocess,'Popen',side_effect=AssertionError('Must not launch')):self.call(launch,[])
    def test_launch_needs_viewer_token(self):
        with patch.dict(launch.os.environ,{'TRYON_TOKEN':''}),self.assertRaises(SystemExit):self.call(launch,['--run'])
    def test_launch_rejects_expired_or_long_deadline(self):
        for deadline in ('999','2300'):
            with self.subTest(deadline=deadline),patch.dict(launch.os.environ,{'TRYON_TOKEN':'local-test-only'}),patch.object(launch.time,'time',return_value=1000),self.assertRaises(SystemExit):self.call(launch,['--run','--deadline',deadline])
    def test_launch_rejects_missing_site(self):
        with tempfile.TemporaryDirectory() as directory,patch.dict(launch.os.environ,{'TRYON_TOKEN':'local-test-only'}),self.assertRaises(SystemExit):self.call(launch,['--run','--site',directory])
    def test_launch_kills_owned_pid_only_at_deadline(self):
        clock=FakeClock();proc=Mock(pid=876543,returncode=0);proc.poll.return_value=None
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);(folder/'share.html').write_text('local test')
            with patch.dict(launch.os.environ,{'TRYON_TOKEN':'local-test-only'}),patch.object(launch.time,'time',clock.time),patch.object(launch.time,'sleep',clock.sleep),patch.object(launch.subprocess,'Popen',return_value=proc) as popen,patch.object(launch.subprocess,'run') as kill:
                self.call(launch,['--run','--deadline','1001','--site',directory,'--cache-root',directory])
                self.assertIn('--interp',popen.call_args.args[0])
                if launch.os.name=='nt':kill.assert_called_once_with(['taskkill','/PID','876543','/T','/F'],check=False)
        self.assertGreaterEqual(clock.now,1001)
    def test_local_deadline_retries_shutdown_only(self):
        clock=FakeClock()
        with tempfile.TemporaryDirectory() as directory:
            state=Path(directory)/'state.json';state.write_text(json.dumps({'deadline':1001}))
            with patch.object(deadline_local.time,'time',clock.time),patch.object(deadline_local.time,'sleep',clock.sleep),patch.object(deadline_local,'configure'),patch.object(deadline_local,'stop',side_effect=[RuntimeError('temporary shutdown error'),None]) as stop,patch.object(manage,'main',side_effect=AssertionError('Must not start')):
                self.call(deadline_local,['--state',str(state),'--modal-profile','fake','--workspace','fake'])
                self.assertEqual(stop.call_count,2)
                self.assertGreaterEqual(clock.now,1004)

class AsyncCall:
    def __init__(self,func):self.aio=func

class CloudWatchTests(unittest.TestCase):
    NAME='fynd-tryon-v2-latency-1234abcd'
    def setUp(self):
        self.clock=FakeClock();self.deadline=1010.;self.stop_ids=[];self.writes=[]
        self.lease={'app_name':self.NAME,'deadline':self.deadline,'armed':False}
        self.stopped=False;self.cancel=False;self.stop_requested=False;self.transient=False;self.late=False;self.active_forever=False
        async def hydrate():return control
        async def get(key):return self.lease.copy() if key=="lease" else self.stop_requested
        async def put(key,value):
            if key=='lease':self.lease=value.copy();self.writes.append(value.copy())
            else:self.stop_requested=value
        control=NS(hydrate=AsyncCall(hydrate),get=AsyncCall(get),put=AsyncCall(put))
        async def apps(request):
            if self.transient:self.transient=False;raise RuntimeError('temporary inventory error')
            own=not self.stopped and (not self.late or self.clock.now>=self.deadline+10)
            rows=[NS(description='fynd-tryon-B200-unrelated',state=1,app_id='b200-do-not-touch')]
            if own:rows.append(NS(description=self.NAME,state=1,app_id='own-h100'))
            return NS(apps=rows)
        async def tasks(request):
            own=not self.stopped and not self.active_forever and (not self.late or self.clock.now>=self.deadline+10)
            return NS(tasks=[NS(app_description=self.NAME,task_id='own-task')] if own else [])
        async def stop(request):
            self.stop_ids.append(request.app_id)
            if not self.active_forever:self.stopped=True
        async def client():return NS(_stub=NS(AppList=apps,TaskList=tasks,AppStop=stop))
        modal=ModuleType('modal');modal.App=lambda name:NS(function=lambda **kw:lambda fn:fn)
        modal.Image=NS(debian_slim=lambda **kw:NS(add_local_file=lambda *args:None))
        modal.is_local=lambda:False;modal.Secret=NS(from_dict=lambda value:value)
        modal.Dict=NS(from_name=lambda *args,**kwargs:control)
        modal_client=ModuleType('modal.client');modal_client._Client=NS(from_env=client)
        proto=ModuleType('modal_proto');proto.api_pb2=NS(APP_STATE_STOPPED=5,AppListRequest=lambda **kw:NS(**kw),TaskListRequest=lambda **kw:NS(**kw),AppStopRequest=lambda **kw:NS(**kw))
        bridge=ModuleType('modal._utils.async_utils')
        bridge.synchronizer=NS(create_blocking=lambda fn:lambda:asyncio.run(fn()))
        self.modules={'modal':modal,'modal.client':modal_client,'modal_proto':proto,'modal._utils.async_utils':bridge}
        self.module_patch=patch.dict(sys.modules,self.modules);self.module_patch.start();self.addCleanup(self.module_patch.stop)
        with patch.dict('os.environ',{'V2_APP_NAME':self.NAME}):
            spec=importlib.util.spec_from_file_location('local_test_cloud_watch',config.ROOT/'cloud_watch.py')
            self.watch=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.watch)
    def run_guard(self):
        with patch.object(self.watch.time,'time',self.clock.time),patch.object(self.watch.asyncio,'sleep',self.clock.asleep):asyncio.run(self.watch.guard(self.deadline))
    def test_deadline_stops_only_owned_h100(self):
        self.run_guard()
        self.assertEqual(set(self.stop_ids),{'own-h100'})
        self.assertTrue(self.lease['shutdown_verified'])
        self.assertFalse(self.lease['armed'])
    def test_preexisting_cancellation_is_not_erased(self):
        self.lease['stop_requested']=True;self.run_guard()
        self.assertTrue(self.writes[0]['stop_requested'])
    def test_transient_inventory_failure_does_not_abandon_shutdown(self):
        self.transient=True;self.run_guard()
        self.assertIn('own-h100',self.stop_ids)
        self.assertTrue(self.lease['shutdown_verified'])
    def test_late_gpu_deployment_is_stopped(self):
        self.late=True;self.run_guard()
        self.assertIn('own-h100',self.stop_ids)
        self.assertTrue(self.lease['shutdown_verified'])
    def test_active_deployment_without_tasks_is_not_verified_stopped(self):
        self.active_forever=True;self.run_guard()
        self.assertFalse(self.lease['shutdown_verified'])
    def test_wrong_control_lease_refused(self):
        self.lease['app_name']='fynd-tryon-B200'
        with self.assertRaises(ValueError):self.run_guard()
        self.assertEqual(self.stop_ids,[])
    def test_early_cancel_keeps_watching_past_original_deadline(self):
        self.deadline=1120.;self.lease['deadline']=self.deadline
        self.lease['stop_requested']=True;self.late=True
        self.run_guard()
        self.assertIn('own-h100',self.stop_ids)
        self.assertGreaterEqual(self.clock.now,self.deadline+60)
    def test_independent_cancellation_is_respected(self):
        self.stop_requested=True;self.run_guard()
        self.assertTrue(self.writes[0]['stop_requested'])
    def test_mismatched_lease_deadline_refused(self):
        self.lease['deadline']=1020
        with self.assertRaises(ValueError):self.run_guard()
        self.assertEqual(self.stop_ids,[])
    def test_private_rpcs_run_on_sdk_owned_loop(self):
        async def owner_loop():return asyncio.get_running_loop()
        owner=real_sdk_synchronizer.create_blocking(owner_loop)()
        previous=self.modules['modal.client']._Client.from_env
        observed=[]
        async def strict_client():
            observed.append(asyncio.get_running_loop())
            if asyncio.get_running_loop() is not owner:
                raise RuntimeError('SDK client used from a different event loop')
            return await previous()
        self.modules['modal.client']._Client.from_env=strict_client
        self.modules['modal._utils.async_utils'].synchronizer=real_sdk_synchronizer
        self.run_guard()
        self.assertTrue(observed)
        self.assertTrue(all(loop is owner for loop in observed))
        self.assertTrue(self.lease['shutdown_verified'])
        self.assertEqual(set(self.stop_ids),{'own-h100'})
    def test_out_of_window_deadline_refused(self):
        self.deadline=2300
        with self.assertRaises(ValueError):self.run_guard()
        self.assertEqual(self.writes,[])


class CloudRuntimeTests(unittest.TestCase):
    NAME='fynd-tryon-v2-latency-1234abcd'
    def setUp(self):
        self.clock=FakeClock()
        self.control={'lease':{'app_name':self.NAME,'deadline':1010.,'armed':True}}
        self.stop=Mock();self.options=[]
        class FakeApp:
            def __init__(app,name):app.name=name
            def function(app,**kwargs):
                self.options.append(kwargs)
                return lambda fn:fn
        FakeApp.lookup=Mock(return_value=NS(stop=self.stop))
        self.fakeapp=FakeApp
        modal=ModuleType('modal');modal.App=FakeApp
        modal.is_local=lambda:False
        modal.Image=NS(debian_slim=lambda **kwargs:object())
        modal.Volume=NS(from_name=lambda *args,**kwargs:object())
        modal.Secret=NS(from_dict=lambda d:d)
        modal.Dict=NS(from_name=lambda *args,**kwargs:self.control)
        modal.concurrent=lambda **kwargs:lambda fn:fn
        modal.web_server=lambda *args,**kwargs:lambda fn:fn
        modal.exception=NS(NotFoundError=type('FakeNotFound',(Exception,),{}))
        self.modal=modal
        self.patches=patch.dict(sys.modules,{'modal':modal});self.patches.start();self.addCleanup(self.patches.stop)
        with patch.dict('os.environ',{'V2_APP_NAME':self.NAME}):self.runtime=self.import_runtime()
    def import_runtime(self):
        spec=importlib.util.spec_from_file_location('local_test_cloud_runtime',config.ROOT/'cloud_h100.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
    def run_runtime(self,fn=None):
        with patch.dict('os.environ',{'TRYON_TOKEN':'local-dummy-viewer'}),patch.object(self.runtime.time,'time',self.clock.time),patch.object(Path,'is_dir',return_value=True),patch.object(Path,'exists',return_value=True),patch.object(self.runtime.subprocess,'Popen') as popen,patch('threading.Thread') as thread:
            (fn or self.runtime.start_runtime)()
            return popen,thread
    def test_h100_only_single_container_declaration(self):
        self.assertEqual(self.options[0]['gpu'],'H100!')
        self.assertEqual(self.options[0]['max_containers'],1)
        self.assertEqual(self.options[0]['min_containers'],0)
        self.assertEqual(self.options[0]['region'],'ap-south')
    def test_scoped_armed_lease_launches_once(self):
        popen,thread=self.run_runtime()
        popen.assert_called_once();thread.return_value.start.assert_called_once()
        self.assertTrue(self.control['lease']['attempt_claimed'])
        self.assertIn('/app/v2_latency/launch.py',popen.call_args.args[0])
    def test_unarmed_lease_cannot_launch(self):
        self.control['lease']['armed']=False
        with self.assertRaisesRegex(RuntimeError,'not armed'):self.run_runtime()
    def test_independent_stop_key_prevents_launch(self):
        self.control['stop_requested']=True
        with self.assertRaisesRegex(RuntimeError,'not armed'):self.run_runtime()
    def test_expired_deadline_cannot_launch(self):
        self.control['lease']['deadline']=999
        with self.assertRaises(RuntimeError):self.run_runtime()
    def test_second_start_is_rejected_and_cancelled(self):
        self.run_runtime()
        with self.assertRaisesRegex(RuntimeError,'single GPU startup'):self.run_runtime()
        self.assertTrue(self.control['stop_requested'])
    def test_missing_model_never_auto_downloads(self):
        with patch.dict('os.environ',{'TRYON_TOKEN':'local-dummy-viewer'}),patch.object(self.runtime.time,'time',self.clock.time),patch.object(Path,'is_dir',return_value=False),patch.object(self.runtime.subprocess,'Popen') as popen:
            with self.assertRaisesRegex(RuntimeError,'do not download'):self.runtime.start_runtime()
            popen.assert_not_called()
    def test_start_failure_stops_only_owned_app(self):
        self.control['lease']['armed']=False
        with self.assertRaises(RuntimeError):self.run_runtime(self.runtime.live)
        self.assertTrue(self.control['stop_requested'])
        self.fakeapp.lookup.assert_called_once_with(self.NAME,environment_name='main',create_if_missing=False)
        self.stop.assert_called_once()
    def test_runtime_exit_requests_scoped_cleanup(self):
        popen,thread=self.run_runtime()
        with patch.object(self.runtime.time,'sleep'):
            thread.call_args.kwargs['target']()
        popen.return_value.wait.assert_called_once()
        self.assertTrue(self.control['stop_requested'])
        self.fakeapp.lookup.assert_called_once_with(self.NAME,environment_name='main',create_if_missing=False)
    def test_cancellation_while_preparing_models_prevents_launch(self):
        def exists(path):self.control['stop_requested']=True;return True
        with patch.dict('os.environ',{'TRYON_TOKEN':'local-dummy-viewer'}),patch.object(self.runtime.time,'time',self.clock.time),patch.object(Path,'is_dir',return_value=True),patch.object(Path,'exists',exists),patch.object(self.runtime.subprocess,'Popen') as popen:
            with self.assertRaisesRegex(RuntimeError,'cancelled or expired'):self.runtime.start_runtime()
            popen.assert_not_called()
    def test_invalid_app_name_rejected(self):
        with patch.dict('os.environ',{'V2_APP_NAME':'fynd-tryon-B200'}),self.assertRaises(ValueError):self.import_runtime()
    def test_local_declaration_requires_approval_flag(self):
        with patch.dict('os.environ',{'V2_APP_NAME':self.NAME,'V2_CLOUD_APPROVED':''}),patch.object(self.modal,'is_local',return_value=True),self.assertRaisesRegex(ValueError,'not been approved'):self.import_runtime()


class WatchdogReadinessTests(unittest.TestCase):
    NAME='fynd-tryon-v2-latency-8765abcd'
    def setUp(self):
        self.clock=FakeClock();self.deadline=2200.
        self.lease={'app_name':self.NAME,'deadline':self.deadline,'armed':False}
        self.control=Mock();self.cancelled=False;self.armed_at=None
        self.control.get.side_effect=self.get
        self.call=Mock();self.call.get.side_effect=TimeoutError('pending')
    def get(self,key):
        if key=='stop_requested':return self.cancelled
        result=self.lease.copy()
        if self.armed_at is not None and self.clock.now>=self.armed_at:result['armed']=True
        return result
    def run_wait(self):
        with patch.object(manage.time,'time',self.clock.time),patch.object(manage.time,'sleep',self.clock.sleep):
            manage.wait_for_watchdog(self.control,self.NAME,self.deadline,self.call)
    def test_cpu_readiness_after_90_seconds_is_accepted(self):
        self.armed_at=1090.;self.run_wait()
        self.assertEqual(self.clock.now,1090.)
        self.assertEqual(self.lease['deadline'],2200.)
    def test_unready_guard_stops_after_180_seconds(self):
        with self.assertRaisesRegex(RuntimeError,'did not arm'):self.run_wait()
        self.assertEqual(self.clock.now,1180.)
        self.call.spawn.assert_not_called()
    def test_original_absolute_deadline_is_never_extended(self):
        self.deadline=1040.;self.lease['deadline']=self.deadline
        with self.assertRaisesRegex(RuntimeError,'did not arm'):self.run_wait()
        self.assertEqual(self.clock.now,1040.)
    def test_cancelled_guard_cannot_enable_gpu(self):
        self.cancelled=True;self.armed_at=1000.
        with self.assertRaisesRegex(RuntimeError,'cancelled'):self.run_wait()
    def test_mismatched_guard_lease_is_rejected(self):
        self.lease['app_name']='fynd-tryon-B200'
        with self.assertRaisesRegex(RuntimeError,'scope/deadline'):self.run_wait()
    def test_finished_unarmed_guard_is_not_treated_as_ready(self):
        self.call.get.side_effect=None;self.call.get.return_value=None
        with self.assertRaisesRegex(RuntimeError,'ended before arming'):self.run_wait()
    def test_guard_execution_error_is_reported_immediately(self):
        self.call.get.side_effect=ValueError('mocked worker error')
        with self.assertRaisesRegex(ValueError,'mocked worker'):self.run_wait()
        self.assertEqual(self.clock.now,1000.)
    def test_armed_guard_returns_without_polling_or_resubmitting(self):
        self.armed_at=1000.;self.run_wait();self.call.get.assert_not_called()
