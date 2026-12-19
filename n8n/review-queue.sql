CREATE TABLE IF NOT EXISTS review_tickets (
    handoff_id text PRIMARY KEY,
    ticket_id text NOT NULL,
    question text NOT NULL,
    reason text NOT NULL CHECK (length(trim(reason)) > 0),
    excerpts jsonb NOT NULL CHECK (jsonb_typeof(excerpts) = 'array'),
    created_at timestamptz NOT NULL DEFAULT now()
);
