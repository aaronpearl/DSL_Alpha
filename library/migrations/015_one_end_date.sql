-- A verdict ends on the day its judgement ended. Two different dates could let in an alpha that
-- was judged on the days a strategy is about to be judged on.
ALTER TABLE judgement ADD CONSTRAINT judgement_and_its_end UNIQUE (judgement_id, last_session);
ALTER TABLE verdict ADD CONSTRAINT verdict_ends_with_its_judgement
    FOREIGN KEY (judgement_id, judged_through) REFERENCES judgement (judgement_id, last_session);
