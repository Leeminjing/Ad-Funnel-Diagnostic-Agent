ALTER TABLE evidence
    ADD COLUMN position integer NOT NULL DEFAULT 0 CHECK (position >= 0),
    DROP CONSTRAINT evidence_pkey,
    ADD PRIMARY KEY (task_id, stage, position);
