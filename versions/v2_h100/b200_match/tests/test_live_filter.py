import base64
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import cv2
import numpy as np
from server_h100 import Live, DEFAULT_PROMPT
from stability import GarmentStabilizer

class LiveTests(unittest.TestCase):
    def setUp(self):
        self.sp=Mock()
        self.sp.session_epoch=4
        self.sp.get_resolution.return_value={'height':24,'width':32}
        self.sp.offer_frame.return_value=True
        self.live=Live(self.sp,lambda f,h,w:f)
        self.live.session_id=9
    def image(self,shape=(24,32,3),value=70,extension='.png'):
        return cv2.imencode(extension,np.full(shape,value,np.uint8))[1].tobytes()
    def conditioning(self,shape=(24,32,3),sid=9,prompt='blue jacket'):
        return self.live.set_conditioning(base64.b64encode(self.image(shape)).decode(),prompt,sid)
    def test_old_session_cannot_blank_current(self):
        self.live.offer(b'frame',100)
        self.live.blank(8)
        self.sp.begin_session.assert_not_called()
        self.assertIsNotNone(self.live.slot)
    def test_current_session_blank_invalidates_pending(self):
        self.live.offer(b'frame',100);self.live.blank(9)
        self.sp.begin_session.assert_called_once()
        self.assertIsNone(self.live.slot)
        self.assertFalse(self.live.slot_event.is_set())
    def test_old_session_cannot_change_garment(self):
        self.assertIsNone(self.conditioning(sid=8))
        self.sp.set_conditioning.assert_not_called()
    def test_joint_conditioning_is_one_call(self):
        self.conditioning()
        self.sp.set_conditioning.assert_called_once()
        self.assertEqual(self.sp.set_conditioning.call_args.args[1],'blue jacket')
    def test_grayscale_garment(self):
        self.conditioning((24,32))
        self.assertEqual(self.sp.set_conditioning.call_args.args[0].shape,(24,32,3))
    def test_transparent_garment_composites_on_white(self):
        pixels=np.zeros((24,32,4),np.uint8)
        raw=cv2.imencode('.png',pixels)[1].tobytes()
        self.live.set_conditioning(base64.b64encode(raw).decode(),'shirt',9)
        self.assertTrue(np.all(self.sp.set_conditioning.call_args.args[0]==255))
    def test_empty_prompt_uses_default(self):
        self.conditioning(prompt='')
        self.assertEqual(self.sp.set_conditioning.call_args.args[1],DEFAULT_PROMPT)
    def test_prompt_length_bounded(self):
        self.conditioning(prompt='x'*900)
        self.assertEqual(len(self.sp.set_conditioning.call_args.args[1]),600)
    def test_invalid_garment_rejected(self):
        for raw in ('not base64!',base64.b64encode(b'not an image').decode()):
            with self.subTest(raw=raw),self.assertRaises(ValueError):self.live.set_conditioning(raw,'shirt',9)
        self.sp.set_conditioning.assert_not_called()
    def test_newest_camera_slot_replaces_older(self):
        self.live.offer(b'old',100);self.live.offer(b'new',200)
        self.assertEqual(self.live.slot[:2],(b'new',200))
        self.assertEqual(self.live.dropped,1)
        self.assertEqual(self.live.slot[3],4)
    def test_feeder_consumes_newest_only(self):
        self.live.offer(b'old',100);self.live.offer(b'new',200)
        stop=threading.Event()
        def feed(*args):stop.set()
        with patch.object(self.live,'feed',side_effect=feed) as call:
            thread=threading.Thread(target=self.live.feeder_loop,args=(stop,));thread.start();thread.join(2)
            self.assertFalse(thread.is_alive())
            call.assert_called_once_with(b'new',200,4)
    def test_invalid_jpeg_does_not_enter_engine(self):
        self.live.feed(b'not jpeg',100,4)
        self.sp.offer_frame.assert_not_called()
    def test_old_epoch_not_counted_as_fed(self):
        self.sp.offer_frame.return_value=False
        self.live.feed(self.image(),100,3)
        self.assertIsNone(self.live.first_fed)
        self.assertEqual(self.live.frames_in,0)
    def test_feed_resizes_and_keeps_timestamp(self):
        self.live.feed(self.image((48,64,3)),123,4)
        image,ts,epoch=self.sp.offer_frame.call_args.args
        self.assertEqual(image.shape,(24,32,3));self.assertEqual(ts,123);self.assertEqual(epoch,4)
    def test_read_preserves_engine_metadata(self):
        self.sp.read_result.return_value=('pixels',{'source_ts':56})
        self.assertEqual(self.live.read(),('pixels',{'source_ts':56}))

class FilterTests(unittest.TestCase):
    def setUp(self):
        self.filter=GarmentStabilizer.__new__(GarmentStabilizer)
        self.filter.strength=.12;self.filter.reset()
        self.raw=np.zeros((96,128,3),np.uint8)
        self.generated=np.full_like(self.raw,100)
        self.mask=np.zeros((96,128),np.float32);self.mask[20:80,30:100]=1
        self.filter.mask=Mock(return_value=self.mask)
    def history(self):self.filter.apply(self.raw,self.generated)
    def test_first_frame_has_no_history(self):
        result=self.filter.apply(self.raw,self.generated)
        np.testing.assert_array_equal(result,self.generated)
        self.assertFalse(self.filter.applied)
    def test_reset_discards_history(self):
        self.history();self.filter.reset()
        self.assertIsNone(self.filter.previous_input);self.assertIsNone(self.filter.previous_result)
    def test_no_confident_mask_uses_current(self):
        self.history();self.filter.mask.return_value=None
        np.testing.assert_array_equal(self.filter.apply(self.raw,self.generated),self.generated)
        self.assertEqual(self.filter.reason,'no_confident_torso')
    def test_filter_exception_uses_current(self):
        self.history();self.filter.mask.side_effect=RuntimeError('CPU pose double failed')
        np.testing.assert_array_equal(self.filter.apply(self.raw,self.generated),self.generated)
        self.assertEqual(self.filter.reason,'filter_error_current_frame_used')
    def test_scene_cut_uses_current(self):
        self.history()
        self.filter.apply(np.full_like(self.raw,255),self.generated)
        self.assertEqual(self.filter.reason,'fast_motion_or_cut')
        self.assertFalse(self.filter.applied)
    def test_large_motion_uses_current(self):
        self.history()
        def flow(a,b,*args):return np.full((*a.shape,2),20,np.float32)
        with patch('stability.cv2.calcOpticalFlowFarneback',side_effect=flow):
            self.filter.apply(self.raw,self.generated)
        self.assertFalse(self.filter.applied)
        self.assertEqual(self.filter.reason,'fast_motion_or_cut')
    def test_real_cpu_flow_affects_torso_only(self):
        self.history();current=np.full_like(self.raw,200)
        result=self.filter.apply(self.raw,current)
        self.assertTrue(self.filter.applied)
        self.assertEqual(result[48,64,0],188)
        self.assertEqual(result[0,0,0],200)
        np.testing.assert_array_equal(self.filter.previous_result,current)
    def test_history_is_nonrecursive(self):
        self.history()
        second=np.full_like(self.raw,200);self.filter.apply(self.raw,second)
        third=np.full_like(self.raw,250);result=self.filter.apply(self.raw,third)
        self.assertEqual(result[48,64,0],244) # 88% current + 12% previous GENERATED, not previously blended output
    def test_shape_change_discards_history(self):
        self.history();rgb=np.zeros((48,64,3),np.uint8);result=np.full_like(rgb,125)
        np.testing.assert_array_equal(self.filter.apply(rgb,result),result)
        self.assertFalse(self.filter.applied)
    def test_zero_strength_does_not_modify_current(self):
        self.history();self.filter.strength=0
        current=np.full_like(self.raw,200)
        np.testing.assert_array_equal(self.filter.apply(self.raw,current),current)
        self.assertFalse(self.filter.applied)
