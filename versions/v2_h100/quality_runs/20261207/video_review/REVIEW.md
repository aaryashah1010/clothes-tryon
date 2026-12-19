# Review of the user-provided H100 recording

Source: `WhatsApp Video 2026-12-07 at 8.05.14 PM.mp4` (59 seconds, 480 x 864). Reviewed locally using timestamped frames; no GPU or paid API was started.

This is a phone filming the laptop browser. It supplies visual evidence of the laptop session, and does not establish direct phone-browser performance.

| Video time | Observation |
|---|---|
| 0-10 s | Blue T-shirt colour and broad shape hold. Small chest lettering changes appearance between sampled frames. |
| 4-6 s | Clear motion delay: near 4.0 s the raw-camera inset has the arm raised while the generated view still has it down. The generated view catches up afterward. |
| 10-22 s | Red T-shirt switch works; broad shape and colour remain coherent during sampled movement. |
| 22-43 s | Dark graphic T-shirt switch works; the large orange/mountain motif remains recognisable. |
| 44-58 s | Light grey CITY LIFE hoodie appears with large lettering and long sleeves, including standing and hand/phone movement. |

## Assessment

The clip supports the user's report that overall appearance is good and there is visible delay. Fine garment details are less stable. It does not establish exact model FPS, a latency number, an accuracy percentage or quality equivalence to B200. The approximately 30 FPS file rate is the phone recording rate.

Some shimmer/blur can come from the phone filming the display, camera movement, exposure and WhatsApp compression. The recording cannot establish the cause of every flicker, or separate GPU time from network, buffering and browser rendering time.

Next useful engineering step, when resumed: measure capture-to-display delay and actual generated/received/drawn FPS, then investigate frame queues and temporal stability. This review made no runtime/model changes and did not restart the GPU.

## Review images

- `overview.jpg`: 5-second overview.
- `early_motion.jpg`: 0-7.5 seconds at half-second intervals.
- `first_switch.jpg`: 8-15.5 seconds.
- `graphic_switch.jpg`: 21-28.5 seconds.
- `late_motion.jpg`: 42-57 seconds.
- `REVIEW.json`: structured observations and limits.

The original run did not capture webcam frames. The user supplied this recording after shutdown; it is now separate review evidence. All 16 manual case scores remain unassigned.
