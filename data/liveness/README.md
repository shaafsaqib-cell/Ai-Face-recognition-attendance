# LBP presentation-attack dataset

Use only consented/authorized local samples. Keep real images and the populated
`manifest.csv` out of version control. The checked-in manifest template has no
sample rows or identities.

Place **single-face crops** under the matching split and category, organized by
pseudonymous identity and capture session:

```text
data/liveness/<train|validation|test>/
  <bona_fide|printed_photo|phone_screen|video_replay>/
    <pseudonymous-identity-id>/<unique-session-id>/<sample>.jpg
```

For a video replay attack, capture still frames from the device while it is
playing the replay. Store the cropped face presentation in `video_replay/` and
keep multiple frames from one recording in the same session group. Do not put
frames from one recording in different splits.

Copy `manifest_template.csv` to the ignored local file `manifest.csv` and add
one row per image. Required values are a project-relative image path, exact
class label, pseudonymous identity ID, globally unique capture session ID, and
split (`train`, `validation`, or `test`). Optional `x,y,width,height` columns
crop a face from a full-frame image; leave all four blank when the image is
already a face crop. The loader rejects identity or session overlap across
splits and requires all four classes in each split.

For deterministic experiments, keep the final manifest with the local
experiment artifacts, record how each group was assigned to a split, and
record the software versions and capture setup. Do not redistribute identity
metadata without consent.

The system requires bona fide, printed photograph, phone-screen photograph,
and video-replay examples in training, validation, and test. Collect enough
independent identities and capture sessions per category for the reported
rates to be meaningful. A small student project dataset provides only a rough
estimate; include counts and limitations in the report.
