# Dataset layout and collection targets

The local dataset folders are created by the application:

```text
data/
├── enrollment/<student_id>/
├── validation/<identity_label>/
├── test/classroom/
├── test/corridor/
├── test/low_light/
├── test/partial_occlusion/
├── unknown/identities/
├── liveness/<train|validation|test>/<bona_fide|printed_photo|phone_screen|video_replay>/
└── spoof/
    ├── printed_photographs/
    ├── phone_screen_photographs/
    └── video_replays/
```

Targets: 30–50 consenting student identities, at least 10 varied enrollment
images per student, at least 10 unknown/impostor identities, and at least 100
spoof samples covering all three attack types. Do not collect any person's face
without permission. Use only project-authorized and consented samples.

`validation/` is separate from enrollment and is used to calibrate the face
recognition threshold. Include held-out images from enrolled students plus
consented people absent from enrollment. Do not reuse enrollment images as
validation images.

`liveness/` is the separate LBP/SVM presentation-attack dataset. Its manifest
requires disjoint pseudonymous identities and capture sessions across training,
validation, and testing; see `liveness/README.md` for its labels and workflow.

Video replay samples can be added as video files in `spoof/video_replays/`;
the other splits accept image samples. Keep unknown identity labels consistent
(for example, use `U-01` for all authorized samples from the same unknown person)
so the dashboard can count unique identities.

Development records labeled `SYNTH-*` contain metadata only and can never hold
face images. No synthetic face images or real identities are generated.

Image files, database files, and CSV exports are ignored by Git. Keep them local,
access-controlled, and within the stated retention period.
