# Student facial data information and consent form

**Project:** Automated Attendance via Face Recognition (BSCS AI project)  
**Policy version:** attendance-biometric-consent-v1

This is an educational project template. The supervisor and institution should review it before use. It is not a statement of legal compliance and is not a substitute for institutional ethics, privacy, or legal review.

## Participant and contacts

- Student name: ______________________________________________
- Student ID (if needed): _____________________________________
- Course / section: ___________________________________________
- Project contact: ____________________________________________
- Supervisor / department privacy contact: ____________________
- Consent date: _______________________________________________

## Information the participant must receive

### Data collected

If I choose biometric enrollment, the project records my name and student ID, a reference to this signed consent, enrollment date and retention date, face images during enrollment, derived SFace face templates (numerical embeddings), image quality and variation metadata, and attendance/liveness decision metadata. The system does not intentionally collect audio. The browser camera frames are processed locally. Original enrollment images are deleted after encrypted templates and non-image quality metadata are created unless I separately consent below to retaining the original images.

If I do not consent to biometric enrollment, the project may keep a normal student roster record and an authorized teacher may enter attendance manually. No face is captured or matched for that student.

### Purpose and access

Data is used only for this local university attendance prototype and its documented evaluation. It is not scraped, used for unrelated purposes, or intentionally sent to external recognition services. The application is configured to bind to localhost and store its database and dataset under a protected local application-data directory. Authorized administrators can manage records and access; assigned teachers can capture consented images, run attendance, and review records. Biometric embeddings are encrypted at rest and are not displayed in the dashboard. The encryption key is held separately from the database.

### Retention

Planned deletion date or period: __________________________________________

The application can assign a default expiry date and an administrator can run the expiry cleanup. Expiry cleanup deletes the student record and associated templates, retained images, biometric metadata, and linked attendance rows. The administrator should explain that downloaded CSVs, backups, operating-system snapshots, or copies made outside the application may require separate handling.

### Voluntary choice, withdrawal, and deletion

Biometric participation is optional. Refusal or withdrawal must not prevent manual attendance recording and must not by itself cause an attendance penalty. I can contact the project or department contact above to withdraw consent or request deletion. The administrator will delete the linked database records and project-managed files under this policy and record a deletion event without retaining biometric information or my student ID in that event.

### Risks and limitations

Face templates are sensitive biometric data. Unauthorized access, mistaken matches, spoof detection errors, or system outages are possible. Liveness checks reduce some presentation attacks but do not stop every attack. This prototype must not be the sole basis for a high-stakes attendance or disciplinary decision; an authorized person must provide review and a manual fallback.

## Consent choice

- [ ] I consent to local biometric enrollment, encrypted SFace template creation, and attendance processing for the purposes above. I understand the stated retention and withdrawal process.
- [ ] I do not consent to biometric enrollment. I may use manual attendance instead.
- [ ] **Optional separate choice:** I explicitly consent to keeping the original enrollment images after encrypted templates have been created, until the retention date above. (Leave unchecked for the default image deletion after enrollment.)

Questions answered and a copy of this information provided: [ ] Yes

- Participant signature: _____________________________________ Date: __________
- Researcher receiving consent: ______________________________ Date: __________
- Secure reference to signed form (recorded in system): _________________________

Keep the signed form separately from the face dataset under restricted access. Do not upload the signed form or signature image into the application.
