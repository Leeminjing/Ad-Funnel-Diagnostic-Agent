CREATE TABLE tasks (
    task_id uuid PRIMARY KEY,
    request jsonb NOT NULL,
    caller text NOT NULL,
    status text NOT NULL CHECK (status IN ('accepted', 'analyzing', 'archived')),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE evidence (
    task_id uuid NOT NULL REFERENCES tasks,
    stage text NOT NULL,
    payload jsonb NOT NULL,
    PRIMARY KEY (task_id, stage)
);

CREATE TABLE task_documents (
    task_id uuid NOT NULL REFERENCES tasks,
    document_id uuid NOT NULL,
    kind text NOT NULL CHECK (kind IN ('experiment', 'remediation')),
    version integer NOT NULL CHECK (version > 0),
    scope jsonb NOT NULL,
    status text NOT NULL CHECK (
        (kind = 'experiment' AND status IN ('pending_approval', 'running', 'completed'))
        OR (kind = 'remediation' AND status IN ('pending_approval', 'executed'))
    ),
    design jsonb NOT NULL,
    PRIMARY KEY (task_id, document_id, version)
);

CREATE TABLE approvals (
    task_id uuid NOT NULL,
    document_id uuid NOT NULL,
    version integer NOT NULL,
    approver text NOT NULL,
    approved boolean NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (task_id, document_id, version),
    FOREIGN KEY (task_id, document_id, version) REFERENCES task_documents
);

CREATE TABLE reports (
    task_id uuid PRIMARY KEY REFERENCES tasks,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE tool_audit (
    audit_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    task_id uuid NOT NULL REFERENCES tasks,
    caller text NOT NULL,
    platform text NOT NULL,
    operation text NOT NULL,
    operation_id text,
    input jsonb NOT NULL,
    outcome text NOT NULL CHECK (outcome IN ('started', 'succeeded', 'denied', 'failed')),
    result jsonb,
    recorded_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX tool_audit_task ON tool_audit (task_id, audit_id);

CREATE TABLE model_calls (
    call_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    task_id uuid NOT NULL REFERENCES tasks,
    agent text NOT NULL,
    messages jsonb NOT NULL,
    result jsonb,
    elapsed_seconds double precision NOT NULL CHECK (elapsed_seconds >= 0),
    recorded_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX model_calls_task ON model_calls (task_id, call_id);

CREATE TABLE knowledge_versions (
    version text PRIMARY KEY,
    manifest jsonb NOT NULL,
    retrieval_evaluation jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE knowledge_fragments (
    version text NOT NULL REFERENCES knowledge_versions,
    fragment_id text NOT NULL,
    source_kind text NOT NULL,
    source_uri text NOT NULL,
    source_version text NOT NULL,
    fragment text NOT NULL,
    PRIMARY KEY (version, fragment_id)
);

CREATE TABLE case_reviews (
    task_id uuid PRIMARY KEY REFERENCES reports,
    reviewer text NOT NULL,
    attribution jsonb NOT NULL,
    finding jsonb,
    recorded_at timestamptz NOT NULL DEFAULT now()
);
