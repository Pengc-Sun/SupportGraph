-- ch09 review queue, evaluation runs, and evidence snapshots.
-- Existing databases: apply once with mysql < sql/ch09-ddl.sql.
SET NAMES utf8mb4;

CREATE TABLE review_queue (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  normalized_question VARCHAR(512) NOT NULL,
  ai_suggested_answer TEXT NULL,
  occurrence_count INT NOT NULL DEFAULT 1,
  review_status ENUM('待审','通过','驳回') NOT NULL DEFAULT '待审',
  approved_answer TEXT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  KEY idx_review_status_occurrence (review_status, occurrence_count),
  KEY idx_review_updated (updated_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE eval_runs (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  triggered_by ENUM('定时','手动') NOT NULL DEFAULT '定时',
  dataset_size INT NOT NULL,
  metrics JSON NOT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  KEY idx_eval_created (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

ALTER TABLE low_confidence_questions
  ADD COLUMN retrieved_chunks JSON NULL,
  ADD COLUMN matched_review_id BIGINT NULL,
  ADD KEY idx_low_conf_review (matched_review_id),
  ADD CONSTRAINT fk_low_conf_review FOREIGN KEY (matched_review_id) REFERENCES review_queue(id);
