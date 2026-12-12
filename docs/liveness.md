# Blink and head movement liveness challenge

This module implements one active challenge-response approach. It is a signal
that a live person performed a requested motion, not proof of identity and not
a complete presentation-attack defense.

## Setup

The eye contour points come from OpenCV Facemark LBF's pretrained 68-point
landmark model. Install the contrib build (the project's requirements select
`opencv-contrib-python`; do not install both OpenCV wheel variants into one
environment). OpenCV's Facemark tutorial points to the pretrained LBF model
hosted by its original contributor. Download it to `models/lbfmodel.yaml`:

```powershell
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml" -OutFile "models/lbfmodel.yaml"
```

The YAML model is about 54 MB. YuNet remains the face detector and provides its
five eye/nose/mouth landmarks for head turns.

Run from the project root:

```powershell
python -m liveness.webcam_demo
```

Press Q or Escape to close. Use `--camera 1` for another camera index,
`--timeout 12` to increase the challenge duration, and `--auto-retry` for
consecutive fresh challenges. YuNet and LBF model paths can be overridden with
`--yunet-model` and `--lbf-model`.

## How the checks work

- The challenge generator uses a cryptographically random action selection and
  a fresh random challenge ID. An attempt expires after a configurable timeout.
- The blink detector calculates Eye Aspect Ratio (EAR) from the two six-point
  eye contours. It requires a temporal **open → closed → open** sequence across
  distinct frames. A single open-eye still cannot pass.
- The head-turn detector estimates a neutral nose-to-eye position from several
  frames, then requires the requested left or right shift. The demo mirrors its
  preview so directions match the participant's view.
- No face, multiple faces, poor landmark fitting, or loss of tracking results
  in rejection or manual review. Glasses are not automatically treated as a
  spoof; if they obscure the eye contours enough to make EAR unreliable, the
  result is manual review.
- The result reports a bounded heuristic score, decision, challenge ID, frame
  count, reason, and elapsed time. The score is not a calibrated probability.
- A completed challenge ID is consumed once per service process. Random fresh
  actions make a fixed previously recorded response less likely to work, but a
  replay that contains the requested action can still pass. The in-memory nonce
  tracking is not persistent across application restarts.

## Limitations and evaluation

Blink/head movement can reject a static printed photograph when the required
motion is absent. A phone or video replay may pass if it contains the requested
blink/turn, and a prepared set of clips can sometimes answer random prompts.
The approach does not reliably stop real-time deepfakes, masks, 3D presentation
attacks, or an adaptive attacker. YuNet/LBF landmarks can also fail in low
light, under occlusion, at small face sizes, or with strong reflections from
glasses. Keep manual review available and combine this signal with the
separate texture-based anti-spoof approach and an authorized spoof evaluation
set. Do not describe this method as perfect anti-spoofing.

For evaluation, record the action, decision, latency, landmark failures,
glasses/lighting condition, and attack type for consented live volunteers and
authorized print/screen/replay trials. Report bona fide rejection and attack
acceptance rates by condition; do not tune thresholds against the test set.
