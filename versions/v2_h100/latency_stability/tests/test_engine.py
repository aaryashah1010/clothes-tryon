import json
import multiprocessing as mp
from multiprocessing import shared_memory
from pathlib import Path
import queue
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
import engine


def wait_for(check, seconds=8):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        item = check()
        if item: return item
        time.sleep(.005)
    raise AssertionError('Timed out waiting for local CPU worker')

class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / 'config.json'
        self.config = {'resolution': {'height': 4, 'width': 8}, 'interpolation_exp': 1,
            'reference_image_resolution': {'height': 4, 'width': 4},
            'default_prompt': 'initial', 'v2_profile': {'temporal_strength': 0}}
        path.write_text(json.dumps(self.config))
        self.sp = engine.StreamProcessor(path)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.close)
    def close(self):
        self.sp.model_inference_subprocess.test_release.set()
        self.sp.stop()
        self.sp.model_inference_subprocess.command_queue.close()
        self.sp.model_inference_subprocess.command_queue.join_thread()
    def conditioned(self):
        epoch = self.sp.begin_session()
        rev = self.sp.set_conditioning(np.full((4, 4, 3), 40, np.uint8), 'blue top')
        return epoch, rev
    def start(self):
        self.sp.start()
        wait_for(lambda: self.sp.counters()['engine_ready'])
    def result(self, seq=None):
        def read():
            item = self.sp.read_result()
            return item if item and (seq is None or item[1]['input_seq'] == seq) else None
        return wait_for(read)
    def test_metadata_roundtrip(self):
        values = mp.Array('d', len(engine.META), lock=False)
        engine.write_meta(values, {'source_ts': 45., 'input_seq': 9, 'epoch': 3})
        self.assertEqual(engine.read_meta(values)['source_ts'], 45)
        self.assertEqual(engine.read_meta(values)['epoch'], 3)
        self.assertEqual(engine.read_meta(values)['stability_ms'], 0)
    def test_reject_old_epoch_input(self):
        epoch, _ = self.conditioned()
        self.assertFalse(self.sp.offer_frame(np.ones((4,8,3), np.uint8), 99, epoch-1))
        self.assertFalse(self.sp.state.input_valid.value)
    def test_stop_rejects_input(self):
        self.sp.state.stop.set()
        self.assertFalse(self.sp.offer_frame(np.ones((4,8,3), np.uint8), 99, 0))
    def test_new_session_clears_pixels_output_and_revision(self):
        epoch, _ = self.conditioned()
        self.sp.offer_frame(np.ones((4,8,3), np.uint8), 99, epoch)
        self.sp.state.output_valid.value = True
        self.sp.begin_session()
        self.assertFalse(self.sp.state.input_valid.value)
        self.assertIsNone(self.sp.read_result())
        self.assertEqual(self.sp.state.requested_revision.value, 0)
        self.assertFalse(np.any(self.sp.input_shared_tensor.to_numpy()))
    def test_conditioning_invalidates_old_output(self):
        self.sp.state.output_valid.value = True
        self.conditioned()
        self.assertIsNone(self.sp.read_result())
        self.assertEqual(self.sp.state.requested_revision.value, 1)
    def test_real_cpu_spawn_preserves_pixel_timestamp_pair(self):
        epoch, revision = self.conditioned()
        self.start()
        pixels = np.zeros((4,8,3), np.uint8); pixels[:] = (11,22,33)
        self.sp.offer_frame(pixels, 123.5, epoch)
        image, meta = self.result()
        np.testing.assert_array_equal(image, pixels)
        self.assertEqual(meta['source_ts'], 123.5)
        self.assertEqual(meta['conditioning_revision'], revision)
        self.assertEqual(meta['epoch'], epoch)
    def test_unchanged_input_is_not_regenerated(self):
        epoch, _ = self.conditioned(); self.start()
        self.sp.offer_frame(np.ones((4,8,3), np.uint8), 100, epoch)
        self.result(); time.sleep(.08)
        self.assertEqual(self.sp.counters()['generated_total'], 1)
        self.assertEqual(self.sp.counters()['scheduler_published_total'], 2)
    def test_inflight_result_does_not_borrow_newest_timestamp(self):
        epoch, _ = self.conditioned()
        worker = self.sp.model_inference_subprocess
        worker.test_block.value = True
        self.start()
        self.sp.offer_frame(np.full((4,8,3), 15, np.uint8), 100, epoch)
        self.assertTrue(worker.test_entered.wait(5))
        self.sp.offer_frame(np.full((4,8,3), 75, np.uint8), 200, epoch)
        worker.test_release.set()
        seen = []
        end = time.monotonic()+3
        while time.monotonic()<end:
            item = self.sp.read_result()
            if item:
                image, meta = item
                if meta['interpolation_index']+1 == meta['interpolation_count']:
                    self.assertIn((int(image[0,0,0]),meta['source_ts']), [(15,100),(75,200)])
                    seen.append(meta['source_ts'])
                if meta['source_ts']==200 and meta['interpolation_index']+1 == meta['interpolation_count']: break
            time.sleep(.001)
        self.assertIn(200, seen)
    def test_session_change_discards_inflight_result(self):
        epoch, _ = self.conditioned(); worker = self.sp.model_inference_subprocess
        worker.test_block.value = True; self.start()
        self.sp.offer_frame(np.full((4,8,3), 15, np.uint8), 100, epoch)
        self.assertTrue(worker.test_entered.wait(5))
        new_epoch = self.sp.begin_session()
        self.sp.set_conditioning(np.zeros((4,4,3),np.uint8), 'new top')
        worker.test_release.set(); worker.test_block.value=False
        time.sleep(.06)
        self.assertIsNone(self.sp.read_result())
        self.assertEqual(self.sp.counters()['generated_total'],0)
        self.sp.offer_frame(np.full((4,8,3), 75, np.uint8),200,new_epoch)
        image, meta = self.result()
        self.assertEqual(meta['epoch'],new_epoch)
        np.testing.assert_array_equal(image,np.full((4,8,3),75,np.uint8))
    def test_garment_change_discards_inflight_result(self):
        epoch, _ = self.conditioned(); worker = self.sp.model_inference_subprocess
        worker.test_block.value=True; self.start()
        self.sp.offer_frame(np.full((4,8,3),15,np.uint8),100,epoch)
        self.assertTrue(worker.test_entered.wait(5))
        revision=self.sp.set_conditioning(np.full((4,4,3),70,np.uint8),'new garment')
        # A newer camera frame must not inherit the previous garment's in-flight result.
        self.sp.offer_frame(np.full((4,8,3),75,np.uint8),200,epoch)
        worker.test_release.set(); worker.test_block.value=False
        image,meta=self.result(2)
        self.assertEqual(meta['conditioning_revision'],revision)
        self.assertEqual(self.sp.counters()['generated_total'],1)
        np.testing.assert_array_equal(image,np.full((4,8,3),75,np.uint8))
    def test_stop_joins_owned_processes_and_unlinks_tensors(self):
        self.start()
        names=[self.sp.input_shared_tensor.name,self.sp.output_shared_tensor.name,self.sp.output_batch_shared_tensor.name]
        self.sp.stop()
        self.assertFalse(self.sp.scheduler.is_alive())
        self.assertFalse(self.sp.model_inference_subprocess.process.is_alive())
        for name in names:
            with self.assertRaises(FileNotFoundError): shared_memory.SharedMemory(name=name)
    def test_hardware_fence_rejects_mock_b200(self):
        worker=self.sp.model_inference_subprocess
        with patch.object(engine.torch.cuda,'get_device_name',return_value='NVIDIA B200'), patch('builtins.print'):
            with self.assertRaisesRegex(RuntimeError,'requires H100'): worker.process_main()
        self.assertTrue(self.sp.state.stop.is_set())
        self.assertIn('B200',worker.shared_state.get('fatal_error'))
    def test_conditioning_coalesces_joint_prompt_and_image(self):
        worker=self.sp.model_inference_subprocess
        worker.command_queue.close(); worker.command_queue.join_thread()
        worker.command_queue=queue.Queue()
        worker.process_init(); worker.stabilizer=None
        worker.command_queue.put(('conditioning',(7,1,np.full((4,4,3),10,np.uint8),'old')))
        worker.command_queue.put(('conditioning',(6,8,np.full((4,4,3),20,np.uint8),'wrong epoch')))
        worker.command_queue.put(('conditioning',(7,3,np.full((4,4,3),30,np.uint8),'latest')))
        worker.conditioning(7)
        self.assertEqual(worker.loaded_revision,3)
        self.assertEqual(worker.process_state['prompt'],'latest')
        self.assertEqual(np.asarray(worker.reference_image)[0,0,0],30)
        worker.input_shared_tensor.shm.close(); worker.output_batch_shared_tensor.shm.close()
        # Restore closable queue for teardown.
        worker.command_queue=mp.Queue()

class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.state=engine.State(); self.state.epoch.value=2; self.state.requested_revision.value=3
        self.batch=engine.SharedTensor((2,4,8,3),create=True)
        self.out=engine.SharedTensor((4,8,3),create=True)
        self.thread=None
        self.addCleanup(self.close)
    def close(self):
        self.state.stop.set()
        if self.thread: self.thread.join(2)
        self.batch.close_and_unlink(); self.out.close_and_unlink()
    def publish(self,number,value=40,epoch=2,revision=3):
        with self.state.batch_lock:
            self.batch.copy_from(np.full((2,4,8,3),value,np.uint8))
            engine.write_meta(self.state.batch_meta,{'epoch':epoch,'conditioning_revision':revision,
                'source_ts':number*100,'pipeline_ms':400,'interpolation_count':2})
            self.state.batch_id.value=number
    def start(self):
        self.thread=threading.Thread(target=engine.schedule,args=({'resolution':{'height':4,'width':8},'interpolation_exp':1},self.batch.name,self.out.name,self.state))
        self.thread.start()
    def test_mismatched_epoch_never_publishes(self):
        self.publish(1,epoch=1); self.start(); time.sleep(.04)
        self.assertFalse(self.state.output_valid.value)
    def test_mismatched_revision_never_publishes(self):
        self.publish(1,revision=2); self.start(); time.sleep(.04)
        self.assertFalse(self.state.output_valid.value)
    def test_new_batch_supersedes_old_interpolation(self):
        self.publish(1); self.start()
        wait_for(lambda:self.state.published.value==1)
        self.publish(4,value=80)
        wait_for(lambda:self.state.published.value>=2)
        with self.state.output_lock:
            meta=engine.read_meta(self.state.output_meta)
            self.assertEqual(meta['source_ts'],400)
            self.assertEqual(meta['interpolation_index'],0)
            self.assertEqual(self.out.to_numpy()[0,0,0],80)
        self.assertEqual(self.state.superseded_batches.value,2)
