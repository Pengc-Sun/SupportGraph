-- ch10 topic classification sidecar results.
CREATE TABLE IF NOT EXISTS topic_classifications (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  question_id BIGINT NOT NULL,
  labels JSON NOT NULL,
  classified_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_topic_question (question_id),
  KEY idx_topic_classified_at (classified_at),
  CONSTRAINT fk_topic_question FOREIGN KEY (question_id)
    REFERENCES low_confidence_questions(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
